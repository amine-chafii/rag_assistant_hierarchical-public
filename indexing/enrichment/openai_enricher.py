import re
import tiktoken

from indexing.enrichment.base_enricher import BaseEnricher
from core.logger import get_logger
from core.config import get_config, get_openai_client

logger = get_logger(__name__)

_ENCODING = tiktoken.get_encoding("cl100k_base")

# Matches standalone acronyms: 2–5 uppercase letters not part of a longer word
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,5}\b")

_SYSTEM = (
    "Tu es un expert en structuration documentaire. "
    "Reformule l'extrait fourni pour le rendre plus clair, concis et exploitable dans un système RAG : "
    "développe les acronymes, clarifie les tournures ambiguës, conserve toutes les informations factuelles. "
    "Réponds UNIQUEMENT avec le texte reformulé, sans commentaire ni introduction."
)

_USER_TMPL = "Extrait de document à reformuler :\n\n{text}"


def _count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def _detect_enrichment_need(text: str, cfg: dict) -> tuple[bool, str]:
    """Determine if a chunk needs LLM enrichment and why.

    Returns (should_enrich, reason) where reason is one of:
    'too_short', 'acronym_detected', 'high_density', or '' (no enrichment needed).
    """
    enrich_cfg = cfg.get("enrichment", {})
    min_tokens = enrich_cfg.get("min_tokens_threshold", 120)
    density_threshold = enrich_cfg.get("density_threshold", 0.30)

    # Condition 1: chunk too short to carry meaningful context alone
    if _count_tokens(text) < min_tokens:
        return True, "too_short"

    # Condition 2: standalone acronym detected (potential loss of meaning without expansion)
    if enrich_cfg.get("acronym_detection", True) and _ACRONYM_RE.search(text):
        return True, "acronym_detected"

    # Condition 3: high conceptual density (>30% words starting with uppercase or digit)
    words = text.split()
    if words:
        technical = sum(1 for w in words if w and (w[0].isupper() or w[0].isdigit()))
        if technical / len(words) > density_threshold:
            return True, "high_density"

    return False, ""


class OpenAIEnricher(BaseEnricher):
    """Targeted LLM enrichment — V2.

    Replaces the 'all-or-nothing' approach with selective enrichment:
    a chunk is enriched only if it is too short, contains an acronym,
    or has high conceptual density. The reason is stored in metadata
    as 'enriched_reason' for audit and debugging.
    """

    def __init__(self):
        self._cfg = get_config()
        self.client = get_openai_client()
        self.model = self._cfg["openai"]["llm_model"]
        self.max_tokens = self._cfg["openai"].get("max_tokens_enrichment", 500)

    def enrich(self, chunks: list) -> list:
        enriched_count = 0
        skipped_count = 0

        for i, chunk in enumerate(chunks):
            should_enrich, reason = _detect_enrichment_need(chunk.text, self._cfg)

            if not should_enrich:
                chunk.metadata["enriched"] = False
                chunk.metadata["enriched_reason"] = ""
                skipped_count += 1
                continue

            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": _USER_TMPL.format(text=chunk.text)},
                    ],
                    max_tokens=self.max_tokens,
                    temperature=0.1,
                )
                chunk.text = resp.choices[0].message.content.strip()
                chunk.metadata["enriched"] = True
                chunk.metadata["enriched_reason"] = reason
                enriched_count += 1
                logger.debug(f"  Chunk {i + 1}/{len(chunks)} enriched (reason={reason})")
            except Exception as e:
                logger.warning(f"  Enrichment failed for chunk {i} (reason={reason}): {e}")
                chunk.metadata["enriched"] = False
                chunk.metadata["enriched_reason"] = reason + "_failed"

        logger.info(
            f"  Enrichment complete: {enriched_count} enriched, {skipped_count} skipped "
            f"(out of {len(chunks)} chunks)"
        )
        return chunks
