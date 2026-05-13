"""
HierarchicalSearcher — récupération en deux étapes : sections → chunks.

Fonctionnement (hierarchical_retrieval.enabled = true) :
  Étape 1 : Recherche hybride sur l'index de sections (vector + BM25 sur titre + texte représentatif).
            Retourne les top_S sections candidates.
  Étape 2 : Recherche hybride sur les chunks, avec un boost pour ceux appartenant aux sections candidates.
            Les chunks hors sections sont conservés (dégradation gracieuse si la détection de section échoue).
  Étape 3 : Sélection par diversité de sections (round-robin par section_path).
  Étape 4 : Boost structurel conditionnel (voisins section/chunk selon le type de question).

Fallback (hierarchical_retrieval.enabled = false) :
  Utilise HybridSearcher (recherche hybride plate vector + BM25 uniquement).

Interface identique à HybridSearcher : search(query, n_results, source_filter)
avec le paramètre optionnel question_type pour l'activation du boost structurel.
"""

from rank_bm25 import BM25Okapi

from retrieval.vector_store import VectorStore
from retrieval.section_store import SectionStore
from retrieval.bm25_index import BM25Index, tokenize
from retrieval.hybrid_search import HybridSearcher, _min_max_normalize, _ocr_quality_factor
from retrieval.diversity_selector import select_diverse_chunks, count_distinct_sections
from retrieval.structural_boost import apply_structural_boost, should_apply_boost
from core.config import get_config
from core.logger import get_logger

logger = get_logger(__name__)


class HierarchicalSearcher:
    """
    Moteur de recherche hiérarchique à deux niveaux (sections → chunks).

    Remplaçant drop-in de HybridSearcher dans l'orchestrateur.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        section_store: SectionStore,
        bm25_index: BM25Index,
        cfg: dict,
    ) -> None:
        self._store = vector_store
        self._sec_store = section_store
        self._bm25 = bm25_index
        self._cfg = cfg

        # Paramètres de la recherche hiérarchique
        hr = cfg.get("hierarchical_retrieval", {})
        self._enabled: bool = hr.get("enabled", True)
        self._top_s: int = hr.get("top_sections", 5)
        self._min_sections: int = hr.get("min_sections", 2)
        self._min_sections_long: int = hr.get("min_sections_long_doc", 3)
        self._long_doc_threshold: int = hr.get("long_doc_chunk_threshold", 200)
        self._sec_vec_w: float = hr.get("section_vector_weight", 0.65)
        self._sec_bm25_w: float = hr.get("section_bm25_weight", 0.35)

        # Paramètres du boost structurel (voisins section/chunk)
        sb = cfg.get("structural_boost", {})
        self._boost_enabled: bool = sb.get("enabled", True)
        self._boost_triggers: list[str] = sb.get("triggers", [
            "synthesis", "comparison_structured", "temporal_or_versioned", "exceptions_limits"
        ])
        self._neighbor_sections: int = sb.get("neighbor_sections", 1)
        self._neighbor_chunks: int = sb.get("neighbor_chunks", 1)
        self._boost_weight: float = sb.get("weight", 0.1)

        # Paramètres de la recherche hybride sur les chunks
        hs = cfg.get("hybrid_search", {})
        self._vec_w: float = hs.get("vector_weight", 0.6)
        self._bm25_w: float = hs.get("bm25_weight", 0.4)
        self._vec_cands: int = hs.get("vector_candidates", 20)
        self._bm25_cands: int = hs.get("bm25_candidates", 20)
        self._ocr_penalty: float = hs.get("ocr_quality_penalty", 0.15)

        # Moteur de recherche plat utilisé en fallback (mode non-hiérarchique)
        self._flat_searcher = HybridSearcher(vector_store, bm25_index, cfg)

        # Index BM25 sur les sections (construit à l'initialisation)
        self._section_bm25: BM25Okapi | None = None
        self._section_docs: list[dict] = []
        if self._enabled:
            self._build_section_bm25()

        logger.info(
            f"HierarchicalSearcher prêt "
            f"(hiérarchique={'ON' if self._enabled else 'OFF'}, "
            f"boost={'ON' if self._boost_enabled else 'OFF'}, "
            f"top_s={self._top_s}, min_sections={self._min_sections})"
        )

    # ── BM25 sections ─────────────────────────────────────────────────────────

    def _build_section_bm25(self) -> None:
        """Construit l'index BM25 sur les titres et textes représentatifs des sections."""
        try:
            self._section_docs = self._sec_store.get_all_sections()
            if self._section_docs:
                corpus = [
                    tokenize(d.get("section_title", "") + " " + d.get("text", ""))
                    for d in self._section_docs
                ]
                self._section_bm25 = BM25Okapi(corpus)
                logger.info(f"  BM25 sections construit — {len(self._section_docs)} sections")
        except Exception as e:
            logger.warning(f"  Échec construction BM25 sections (non bloquant) : {e}")
            self._section_bm25 = None
            self._section_docs = []

    def refresh_section_bm25(self) -> None:
        """Reconstruit le BM25 sections après l'indexation de nouveaux documents."""
        self._build_section_bm25()

    # ── Étape 1 : Recherche de sections ──────────────────────────────────────

    def _search_sections(
        self,
        query: str,
        source_filter: list[str] | None,
    ) -> list[dict]:
        """Recherche hybride sur la collection sections → top_s sections avec scores."""
        top_s = self._top_s

        # Recherche vectorielle sur les sections
        vec_sections = self._sec_store.search(query, top_s=top_s * 2, source_filter=source_filter)

        # Recherche BM25 sur les sections
        bm25_sections: list[dict] = []
        if self._section_bm25 and self._section_docs:
            from retrieval.bm25_index import tokenize, _expand_query
            expanded = _expand_query(query, self._cfg)
            tokens = tokenize(expanded)
            if tokens:
                scores = self._section_bm25.get_scores(tokens)
                candidates = []
                for i, score in enumerate(scores):
                    doc = self._section_docs[i]
                    if source_filter and doc.get("source") not in source_filter:
                        continue
                    if score > 0.0:
                        candidates.append({**doc, "bm25_score": float(score)})
                candidates.sort(key=lambda x: x["bm25_score"], reverse=True)
                bm25_sections = candidates[:top_s * 2]

        # Normalisation min-max et fusion des scores
        vec_sections = _min_max_normalize(vec_sections, "vector_score") if vec_sections else vec_sections
        bm25_sections = _min_max_normalize(bm25_sections, "bm25_score") if bm25_sections else bm25_sections

        merged: dict[str, dict] = {}
        for s in vec_sections:
            sid = s["id"]
            merged[sid] = {**s, "section_score": self._sec_vec_w * s.get("vector_score_norm", 0.0)}

        for s in bm25_sections:
            sid = s["id"]
            bm25_contrib = self._sec_bm25_w * s.get("bm25_score_norm", 0.0)
            if sid in merged:
                merged[sid]["section_score"] += bm25_contrib
                merged[sid]["bm25_score"] = s.get("bm25_score", 0.0)
            else:
                merged[sid] = {**s, "section_score": bm25_contrib}

        result = sorted(merged.values(), key=lambda x: x["section_score"], reverse=True)[:top_s]

        if result:
            paths = [s.get("section_path", "?") for s in result]
            logger.info(f"  [Étape 1] Top-{top_s} sections candidates : {paths}")

        return result

    # ── Étape 2 : Recherche de chunks avec boost section ─────────────────────

    def _search_chunks_hierarchical(
        self,
        query: str,
        candidate_section_paths: list[str],
        n_results: int,
        source_filter: list[str] | None,
    ) -> list[dict]:
        """
        Recherche hybride sur les chunks avec un boost additif pour les chunks
        appartenant aux sections candidates identifiées à l'étape 1.

        Sur-récupère 3× le nombre voulu, puis applique le boost avant sélection finale.
        """
        fetch_k = max(n_results * 3, self._vec_cands)

        vec_results = self._store.vector_search(query, n_results=fetch_k, source_filter=source_filter)
        bm25_results = self._bm25.search(query, n_results=fetch_k, source_filter=source_filter)

        vec_results = _min_max_normalize(vec_results, "vector_score")
        bm25_results = _min_max_normalize(bm25_results, "bm25_score")

        # Fusion hybride par chunk ID
        merged: dict[str, dict] = {}
        for c in vec_results:
            merged[c["id"]] = {
                **c,
                "hybrid_score": self._vec_w * c.get("vector_score_norm", 0.0),
            }
        for c in bm25_results:
            contrib = self._bm25_w * c.get("bm25_score_norm", 0.0)
            if c["id"] in merged:
                merged[c["id"]]["hybrid_score"] += contrib
                merged[c["id"]]["bm25_score"] = c["bm25_score"]
            else:
                merged[c["id"]] = {**c, "hybrid_score": contrib, "vector_score": 0.0}

        # Pénalité qualité OCR (pages à fort taux de reconnaissance automatique)
        for chunk in merged.values():
            factor = _ocr_quality_factor(chunk.get("metadata", {}), self._ocr_penalty)
            if factor < 1.0:
                chunk["hybrid_score"] *= factor

        # Boost additif pour les chunks dans les sections candidates
        # Le boost est proportionnel au rang inverse de la section (1ère section = boost max)
        candidate_set = set(candidate_section_paths)
        if candidate_set:
            for chunk in merged.values():
                sp = chunk.get("metadata", {}).get("section_path", "")
                if sp in candidate_set:
                    rank = candidate_section_paths.index(sp) if sp in candidate_section_paths else self._top_s
                    boost = 0.08 * (1.0 - rank / max(self._top_s, 1))
                    chunk["hybrid_score"] = min(1.0, chunk["hybrid_score"] + boost)
                    chunk["in_candidate_section"] = True

        ranked = sorted(merged.values(), key=lambda x: x["hybrid_score"], reverse=True)

        in_section = sum(1 for c in ranked[:n_results] if c.get("in_candidate_section"))
        logger.info(
            f"  [Étape 2] {len(ranked)} candidats → top-{n_results}, "
            f"{in_section} dans les sections candidates"
        )
        return ranked

    # ── Ajustement min_sections selon longueur du document ───────────────────

    def _effective_min_sections(self, source_filter: list[str] | None) -> int:
        """Retourne le nombre minimum de sections requis selon la taille du corpus."""
        total = self._store.collection_count()
        if total >= self._long_doc_threshold:
            return self._min_sections_long
        return self._min_sections

    # ── Interface publique ────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        n_results: int | None = None,
        source_filter: list[str] | None = None,
        question_type: str = "general",
        coverage: str | None = None,
    ) -> list[dict]:
        """
        Point d'entrée principal — mode hiérarchique si activé, sinon fallback plat.

        Args:
            query:         Requête de recherche.
            n_results:     Nombre de chunks à retourner (surcharge hybrid_search.top_k).
            source_filter: Liste des noms de fichiers à inclure (None = tous).
            question_type: Type de question pour le déclenchement du boost structurel.
            coverage:      Si "partial", le boost structurel est activé même hors triggers.
        """
        k = n_results or self._cfg.get("hybrid_search", {}).get("top_k", 8)

        # Fallback plat si mode hiérarchique désactivé ou index sections vide
        if not self._enabled or self._sec_store.collection_count() == 0:
            return self._flat_searcher.search(query, n_results=k, source_filter=source_filter)

        # Étape 1 : Recherche sur l'index de sections
        top_sections = self._search_sections(query, source_filter)
        candidate_paths = [s.get("section_path", "") for s in top_sections]

        # Étape 2 : Recherche hybride sur les chunks avec boost section
        chunks = self._search_chunks_hierarchical(query, candidate_paths, k, source_filter)

        # Étape 3 : Sélection par diversité (garantie de représentation multi-section)
        min_s = self._effective_min_sections(source_filter)
        chunks = select_diverse_chunks(chunks, top_k=k, min_sections=min_s)

        # Étape 4 : Boost structurel conditionnel (voisins selon structure documentaire)
        if self._boost_enabled and should_apply_boost(
            question_type, chunks, min_sections=min_s, coverage=coverage
        ):
            chunks = apply_structural_boost(
                chunks=chunks,
                vector_store=self._store,
                top_k=k,
                neighbor_chunks=self._neighbor_chunks,
                neighbor_sections=self._neighbor_sections,
                weight=self._boost_weight,
            )

        return chunks[:k]

    def cache_info(self) -> str:
        """Retourne les statistiques du cache d'embeddings."""
        return self._store.cache_info()
