import json
import time

from openai import OpenAI
from core.logger import get_logger

logger = get_logger(__name__)

_SYSTEM = """\
Tu es un assistant d'analyse de questions documentaires.
Ta mission : analyser la question posée par l'utilisateur pour optimiser la recherche dans une base documentaire.

Retourne UNIQUEMENT un objet JSON valide avec ces champs :
{
  "question_type": "lookup|factual|comparative|comparison_structured|synthesis|procedural|definition|exceptions_limits|temporal_or_versioned|general",
  "key_terms": [],
  "is_ambiguous": false,
  "ambiguity_reason": "",
  "clarification_question": "",
  "reformulated_query": "",
  "confidence": 0.9
}

Types de questions :
- lookup               : recherche d'une valeur précise, d'un chiffre, d'une date, d'un identifiant
- factual              : fait précis sur un seul sujet (qui, quoi, quand, où)
- comparative          : comparaison de 2 éléments sur un ou plusieurs critères
- comparison_structured: comparaison multi-critères structurée de plusieurs entités ou versions
- synthesis            : synthèse de plusieurs sources ou documents sur un thème commun
- procedural           : étapes d'un processus, marche à suivre, comment faire
- definition           : définition ou explication d'un concept, d'un terme
- exceptions_limits    : cas particuliers, exceptions, conditions limites, dérogations, seuils
- temporal_or_versioned: évolution dans le temps, différences entre versions, historique
- general              : question générale ne rentrant dans aucun autre type

Règles :
- key_terms : 3 à 6 termes clés pour la recherche documentaire.
- is_ambiguous=true si la question est trop vague ou manque d'un contexte indispensable.
- clarification_question : en français, concise, UNIQUEMENT si is_ambiguous=true. Sinon "".
- reformulated_query : question réécrite avec acronymes développés, optimisée pour la recherche sémantique.
- Réponds UNIQUEMENT en JSON valide, sans markdown ni texte additionnel.\
"""

_MAX_RETRIES = 3
_RETRY_WAIT = 1.5


class QuestionAnalyzer:
    """Step 2 of the agentic chain.

    Classifies the question into one of 10 types and extracts key terms.
    Types comparative, comparison_structured, synthesis, temporal_or_versioned
    trigger question decomposition in the orchestrator.
    Types lookup and definition get smaller top_k; synthesis and comparison_structured
    get larger top_k for broader multi-document coverage.
    """

    def __init__(self, openai_client: OpenAI, cfg: dict) -> None:
        self._client = openai_client
        self._model: str = cfg["openai"]["llm_model"]
        self._max_tokens: int = cfg["openai"].get("max_tokens_analysis", 800)

    def analyze(self, question: str, memory_context: str = "") -> dict:
        user_content = question
        if memory_context:
            user_content = f"[Contexte conversation :\n{memory_context}]\n\nQuestion : {question}"

        last_error = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": user_content},
                    ],
                    max_tokens=self._max_tokens,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                result: dict = json.loads(resp.choices[0].message.content)
                # 🛡️ Garde-fou cohérence ambiguïté
                if result.get("is_ambiguous") and not result.get("ambiguous_term"):
                    logger.warning("Analyzer returned is_ambiguous=true without ambiguous_term")

                logger.info(
                    f"Analyzer -> type={result.get('question_type')} "
                    f"ambiguous={result.get('is_ambiguous')} "
                    f"terms={result.get('key_terms')}"
                )
                return result
            except Exception as e:
                last_error = e
                if attempt < _MAX_RETRIES:
                    wait = _RETRY_WAIT * (2 ** (attempt - 1))
                    logger.warning(f"Analyzer error (attempt {attempt}/{_MAX_RETRIES}), retry in {wait}s: {e}")
                    time.sleep(wait)

        logger.error(f"Analyzer failed after {_MAX_RETRIES} attempts: {last_error}")
        return {
            "question_type": "general",
            "key_terms": [],
            "is_ambiguous": False,
            "ambiguity_reason": "",
            "clarification_question": "",
            "reformulated_query": question,
            "confidence": 0.5,
        }
