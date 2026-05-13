import json
import time

from openai import OpenAI
from core.logger import get_logger

logger = get_logger(__name__)

_SYSTEM = """\
Tu es un expert en décomposition de questions complexes pour un système RAG documentaire.

Ta mission : évaluer si une question complexe peut être décomposée en sous-questions atomiques et
indépendantes, chacune ciblant un aspect précis susceptible d'être couvert par un document distinct.

Retourne UNIQUEMENT un objet JSON valide :
{
  "needs_decomposition": true,
  "sub_questions": [
    "Sous-question atomique 1",
    "Sous-question atomique 2"
  ],
  "decomposition_strategy": "parallel"
}

Règles :
- needs_decomposition=false si la question porte sur un seul aspect (pas de décomposition nécessaire).
- Entre 2 et 4 sous-questions maximum. Pas de redondance entre elles.
- Chaque sous-question doit être autonome et directement recherchable dans une base documentaire.
- decomposition_strategy="parallel" si les sous-questions sont indépendantes (par défaut).
- decomposition_strategy="sequential" uniquement si chaque sous-réponse dépend de la précédente.
- Réponds UNIQUEMENT en JSON valide, sans markdown ni texte additionnel.\
"""

_MAX_RETRIES = 3
_RETRY_WAIT = 1.5


class QuestionDecomposer:
    """Decomposes complex questions into atomic sub-questions for parallel retrieval.

    Activated only for question types declared in decomposer.trigger_types
    (default: comparative, synthesis, comparison_structured, temporal_or_versioned).

    Each sub-question triggers an independent hybrid search. Results are merged
    by the orchestrator before coverage validation, improving multi-document coverage.
    """

    def __init__(self, openai_client: OpenAI, cfg: dict) -> None:
        self._client = openai_client
        self._model: str = cfg["openai"]["llm_model"]
        self._max_tokens: int = cfg["openai"].get("max_tokens_decomposition", 400)
        decomp_cfg = cfg.get("decomposer", {})
        self._enabled: bool = decomp_cfg.get("enabled", True)
        self._trigger_types: list[str] = decomp_cfg.get("trigger_types", [
            "comparative", "synthesis", "comparison_structured", "temporal_or_versioned",
        ])
        self._max_sub: int = decomp_cfg.get("max_sub_questions", 4)

    def should_decompose(self, question_type: str) -> bool:
        return self._enabled and question_type in self._trigger_types

    def decompose(self, question: str) -> dict:
        """Decompose question into sub-questions. Returns safe fallback on failure."""
        last_error = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": f"Question à décomposer : {question}"},
                    ],
                    max_tokens=self._max_tokens,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                result: dict = json.loads(resp.choices[0].message.content)
                # Cap to configured maximum
                subs = result.get("sub_questions", [])[:self._max_sub]
                result["sub_questions"] = subs
                logger.info(
                    f"Decomposer -> needs={result.get('needs_decomposition')} "
                    f"sub_questions={len(subs)} strategy={result.get('decomposition_strategy')}"
                )
                return result
            except Exception as e:
                last_error = e
                if attempt < _MAX_RETRIES:
                    wait = _RETRY_WAIT * (2 ** (attempt - 1))
                    logger.warning(
                        f"Decomposer error (attempt {attempt}/{_MAX_RETRIES}), "
                        f"retry in {wait}s: {e}"
                    )
                    time.sleep(wait)

        logger.error(f"Decomposer failed after {_MAX_RETRIES} attempts: {last_error}")
        return {
            "needs_decomposition": False,
            "sub_questions": [],
            "decomposition_strategy": "parallel",
        }
