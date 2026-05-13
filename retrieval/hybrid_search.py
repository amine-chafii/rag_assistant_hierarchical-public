"""
HybridSearcher — fusion pondérée de la recherche vectorielle et lexicale (BM25).

Algorithme de fusion :
  1. Recherche vectorielle (similarité cosinus via ChromaDB)
  2. Recherche BM25 (lexicale avec expansion de requête)
  3. Normalisation min-max indépendante des deux scores
  4. Fusion par chunk ID :
       hybrid_score = vector_weight × vector_score_norm + bm25_weight × bm25_score_norm
  5. Pénalité OCR appliquée après fusion (réduction progressive au-delà de 60% d'OCR)

Utilisé directement (mode plat) ou comme moteur sous-jacent du HierarchicalSearcher.
"""

from retrieval.vector_store import VectorStore
from retrieval.bm25_index import BM25Index
from core.logger import get_logger

logger = get_logger(__name__)


def _min_max_normalize(chunks: list[dict], score_key: str) -> list[dict]:
    """Normalise score_key dans [0,1] en place et ajoute la clé '{score_key}_norm'."""
    scores = [c[score_key] for c in chunks]
    if not scores:
        return chunks
    min_s, max_s = min(scores), max(scores)
    span = max_s - min_s if max_s != min_s else 1.0
    for c in chunks:
        c[f"{score_key}_norm"] = (c[score_key] - min_s) / span
    return chunks


def _ocr_quality_factor(metadata: dict, max_penalty: float) -> float:
    """Facteur multiplicatif de score [1-max_penalty, 1.0] selon le taux d'OCR du chunk.

    Les chunks à fort taux OCR (> 60%) reçoivent une pénalité progressive
    reflétant une fiabilité du texte réduite. Interpolation linéaire :
      ocr_ratio = 0.6 → facteur = 1.0 (pas de pénalité)
      ocr_ratio = 1.0 → facteur = 1 - max_penalty
    """
    ocr_ratio = float(metadata.get("ocr_ratio", 0.0))
    if ocr_ratio <= 0.6:
        return 1.0
    return 1.0 - max_penalty * ((ocr_ratio - 0.6) / 0.4)


class HybridSearcher:
    """
    Moteur de recherche hybride : similarité vectorielle + BM25 lexical.

    Les scores de chaque voie sont normalisés min-max indépendamment,
    puis fusionnés par ID de chunk avec pondération configurable.
    La pénalité OCR est appliquée après fusion.
    """

    def __init__(self, vector_store: VectorStore, bm25_index: BM25Index, cfg: dict) -> None:
        self._store = vector_store
        self._bm25 = bm25_index
        hs = cfg.get("hybrid_search", {})
        self._vec_w: float = hs.get("vector_weight", 0.6)
        self._bm25_w: float = hs.get("bm25_weight", 0.4)
        self._top_k: int = hs.get("top_k", 8)
        self._vec_cands: int = hs.get("vector_candidates", 20)
        self._bm25_cands: int = hs.get("bm25_candidates", 20)
        self._ocr_penalty: float = hs.get("ocr_quality_penalty", 0.15)

    def search(
        self,
        query: str,
        n_results: int | None = None,
        source_filter: list[str] | None = None,
    ) -> list[dict]:
        """Lance la recherche hybride et retourne les top-k chunks fusionnés."""
        k = n_results or self._top_k

        vec_results = self._store.vector_search(query, n_results=self._vec_cands, source_filter=source_filter)
        bm25_results = self._bm25.search(query, n_results=self._bm25_cands, source_filter=source_filter)

        vec_results = _min_max_normalize(vec_results, "vector_score")
        bm25_results = _min_max_normalize(bm25_results, "bm25_score")

        # Fusion par chunk ID
        merged: dict[str, dict] = {}

        for c in vec_results:
            merged[c["id"]] = {
                **c,
                "hybrid_score": self._vec_w * c.get("vector_score_norm", 0.0),
            }

        for c in bm25_results:
            bm25_contrib = self._bm25_w * c.get("bm25_score_norm", 0.0)
            if c["id"] in merged:
                merged[c["id"]]["hybrid_score"] += bm25_contrib
                merged[c["id"]]["bm25_score"] = c["bm25_score"]
            else:
                merged[c["id"]] = {
                    **c,
                    "hybrid_score": bm25_contrib,
                    "vector_score": 0.0,
                }

        # Pénalité OCR post-fusion
        for chunk in merged.values():
            factor = _ocr_quality_factor(chunk.get("metadata", {}), self._ocr_penalty)
            if factor < 1.0:
                chunk["hybrid_score"] *= factor

        results = sorted(merged.values(), key=lambda x: x["hybrid_score"], reverse=True)[:k]

        logger.debug(
            f"RechercheHybride '{query[:60]}' → "
            f"{len(vec_results)} vec + {len(bm25_results)} BM25 → {len(results)} fusionnés (k={k})"
        )
        return results
