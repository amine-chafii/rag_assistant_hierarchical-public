import json
import time

from openai import OpenAI
from core.logger import get_logger

logger = get_logger(__name__)

_SYSTEM = """\
Tu es un expert technique chargé d’évaluer si les extraits fournis
permettent de répondre à la question, explicitement OU par inférence raisonnable.

IMPORTANT :
- L'information n'a PAS besoin d'être formulée mot pour mot comme la question.
- Une réponse est valable si elle peut être déduite logiquement par un expert
  à partir des extraits.
- L'information peut être répartie sur plusieurs extraits.
- Pour les questions de définition ou factuelles, accepte les descriptions
  techniques implicites.

Réponds UNIQUEMENT en JSON valide :
{
  "coverage": "complete|partial|absent",
  "covered_aspects": [],
  "missing_aspects": [],
  "warning": "",
  "can_answer": true,
  "inference_allowed": false,
  "inference_type": "",
  "indexing_guidance": ""
}

Définitions :
- coverage :
  - "complete" : les extraits permettent de répondre clairement, même par reformulation.
  - "partial"  : les extraits permettent de répondre partiellement ou par inférence.
  - "absent"   : aucune information pertinente, même indirecte, n'est présente.
- can_answer :
  - true si une réponse utile peut être produite à partir des extraits.
- inference_allowed :
  - true si une réponse par inférence experte est autorisée par le système.
  - false dans tous les autres cas.
- inference_type :
  - "implicit" : inférence directe à partir d'éléments explicitement décrits.
  - "absence_of_mechanism" : inférence basée sur l'absence volontaire d'un mécanisme
    clairement décrit ailleurs dans les documents.
- covered_aspects :
  - liste des éléments de la question couverts par les extraits.
- missing_aspects :
  - liste des éléments non couverts par les extraits.
- indexing_guidance :
  - suggestion indiquant quel type de document permettrait de compléter la couverture.

Règles :
- Si au moins un aspect central est couvert, NE PAS mettre coverage="absent".
- Si coverage="partial", can_answer DOIT être true.
- Utilise "absent" uniquement si aucune déduction raisonnable n'est possible.\
"""

_MAX_RETRIES = 3
_RETRY_WAIT = 1.5


class CoverageValidator:
    """Step 7 of the agentic chain.

    Returns an enriched coverage report:
    - explicit covered_aspects vs missing_aspects breakdown
    - indexing_guidance to help users understand what to index for fuller coverage
    """

    def __init__(self, openai_client: OpenAI, cfg: dict) -> None:
        self._client = openai_client
        self._model: str = cfg["openai"]["llm_model"]
        self._max_tokens: int = cfg["openai"].get("max_tokens_validation", 600)

    def validate(self, question: str, chunks: list[dict], question_type: str = "general") -> dict:
        if not chunks:
            return {
                "coverage": "absent",
                "covered_aspects": [],
                "missing_aspects": ["Aucune information disponible sur ce sujet"],
                "warning": "Aucun document pertinent trouvé dans la base documentaire.",
                "can_answer": False,
                "indexing_guidance": (
                    "Indexez des documents traitant directement du sujet de votre question."
                ),
            }

        context_lines = []
        for c in chunks[:6]:
            meta = c["metadata"]
            context_lines.append(
                f"[Chunk {c.get('id', '?')} | Source: {meta.get('source', '?')} "
                f"| Page {meta.get('page', '?')} | Section: {meta.get('section', '?')}]\n"
                f"{c['text'][:400]}"
            )
        context = "\n\n---\n\n".join(context_lines)

        last_error = None
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": _SYSTEM},
                        {
                            "role": "user",                           
                            "content": (
                                    f"Type de question : {question_type}\n"
                                    f"Question : {question}\n\n"
                                    f"Extraits récupérés :\n{context}"
                            ),

                        },
                    ],
                    max_tokens=self._max_tokens,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
                result: dict = json.loads(resp.choices[0].message.content)
      
                # Autoriser l'inférence experte par absence de mécanisme
                if result.get("coverage") == "partial" and result.get("can_answer"):
                    if question_type in {"procedural", "definition"}:
                        result["inference_allowed"] = True
                        result["inference_type"] = "absence_of_mechanism"
                        result["warning"] = (
                            "Certains éléments de la réponse reposent sur une déduction experte "
                            "à partir de l'absence de mécanisme décrit dans les documents."
                        )

                # Anti-lookup strict: si lookup (downgradé en factual) et chunks présents,
                # on interdit coverage=absent sauf s'il n'y a vraiment rien de pertinent.
                if question_type in {"factual", "definition"}:
                    if result.get("coverage") == "absent" and len(chunks) > 0:
                        result["coverage"] = "partial"
                        result["can_answer"] = True
                        result["warning"] = (
                            "Réponse déduite à partir des documents disponibles "
                            "(information non formulée explicitement)."
                        )

                logger.info(
                    f"Coverage -> {result.get('coverage')} "
                    f"can_answer={result.get('can_answer')} "
                    f"covered={len(result.get('covered_aspects', []))} "
                    f"missing={len(result.get('missing_aspects', []))}"
                )
                return result
            except Exception as e:
                last_error = e
                if attempt < _MAX_RETRIES:
                    wait = _RETRY_WAIT * (2 ** (attempt - 1))
                    logger.warning(f"Validator error (attempt {attempt}/{_MAX_RETRIES}), retry in {wait}s: {e}")
                    time.sleep(wait)

        logger.error(f"Validator failed after {_MAX_RETRIES} attempts: {last_error}")
        return {
            "coverage": "error",
            "covered_aspects": [],
            "missing_aspects": [],
            "warning": f"Erreur de validation après {_MAX_RETRIES} tentatives : {last_error}",
            "can_answer": False,
            "indexing_guidance": "",
        }
