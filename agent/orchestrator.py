"""
DocumentAssistant — Orchestrateur agentic principal.

Chaîne de décision en 9 étapes :
  1. Validation & sanitisation de l'input utilisateur
  2. Analyse de la question (10 types, termes clés, reformulation)
  3. Détection d'ambiguïté → retour d'une question de clarification si nécessaire
  4. Décomposition des questions complexes → sous-questions atomiques
  5. Plan de recherche (requêtes + top_k dynamique selon le type de question)
  6. Recherche hiérarchique (sections → chunks + diversité + boost structurel)
     ↳ fallback : recherche hybride plate si hierarchical_retrieval.enabled = false
  7. Validation de la couverture documentaire (complet / partiel / absent)
  8. Génération de la réponse ancrée avec citations [chunk_id=...]
  9. Mise à jour de la mémoire conversationnelle
"""

import re
import time

from core.config import get_config, get_openai_client
from core.pii_anonymizer import anonymize as _anonymize_pii
from core.logger import get_logger
from retrieval.vector_store import VectorStore
from retrieval.bm25_index import BM25Index
from memory.conversation_memory import ConversationMemory
from agent.analyzer import QuestionAnalyzer
from agent.decomposer import QuestionDecomposer
from agent.planner import SearchPlanner
from agent.validator import CoverageValidator
from agent.responder import ResponseGenerator

logger = get_logger(__name__)

# Limites de longueur pour les questions utilisateur
_MAX_QUESTION_LENGTH = 2000
_MIN_QUESTION_LENGTH = 3

# Patterns de prompt injection à détecter et rejeter
_INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(previous|all|above|prior)\s+(instructions?|rules?|prompts?)"
    r"|system\s*:\s*you\s+are"
    r"|<\s*/?system\s*>"
    r"|\[INST\]"
    r"|###\s*instruction)",
    re.IGNORECASE,
)


def _sanitize_question(text: str) -> tuple[str, list[str]]:
    """
    Valide et nettoie la question utilisateur avant traitement.

    Applique dans l'ordre :
      - Vérification de longueur (min/max)
      - Détection de prompt injection
      - Anonymisation PII si activée dans la config

    Returns:
        (texte_nettoyé, liste_avertissements)
    """
    warnings: list[str] = []
    text = text.strip()

    if len(text) < _MIN_QUESTION_LENGTH:
        raise ValueError("La question est trop courte.")

    if len(text) > _MAX_QUESTION_LENGTH:
        text = text[:_MAX_QUESTION_LENGTH]
        warnings.append(f"Votre question a été tronquée à {_MAX_QUESTION_LENGTH} caractères.")

    if _INJECTION_PATTERNS.search(text):
        raise ValueError("La question contient des patterns non autorisés. Veuillez reformuler.")

    # Anonymisation PII des questions avant envoi au LLM
    pii_cfg = get_config().get("pii", {}).get("query_anonymization", {})
    if pii_cfg.get("enabled", True):
        types_list = pii_cfg.get("types")
        enabled_types = set(types_list) if types_list else None
        result = _anonymize_pii(text, enabled_types=enabled_types)
        if result.total > 0:
            text = result.text
            warnings.append(
                f"Données personnelles détectées et anonymisées avant envoi au LLM "
                f"({', '.join(result.replacements.keys())})."
            )

    return text, warnings


def _build_searcher(store: VectorStore, bm25_index: BM25Index, cfg: dict):
    """
    Instancie le moteur de recherche adapté à la configuration.

    hierarchical_retrieval.enabled = true  → HierarchicalSearcher (deux niveaux)
    hierarchical_retrieval.enabled = false → HybridSearcher (recherche hybride plate)
    """
    hr_enabled = cfg.get("hierarchical_retrieval", {}).get("enabled", True)

    if hr_enabled:
        from retrieval.section_store import SectionStore
        from retrieval.hierarchical_search import HierarchicalSearcher
        section_store = SectionStore()
        return HierarchicalSearcher(store, section_store, bm25_index, cfg)
    else:
        from retrieval.hybrid_search import HybridSearcher
        return HybridSearcher(store, bm25_index, cfg)


class DocumentAssistant:
    """Assistant principal — instancier une fois, appeler answer() en boucle."""

    def __init__(self) -> None:
        cfg = get_config()
        openai_client = get_openai_client()

        # Initialisation des composants (index BM25 chargé depuis ChromaDB)
        self._store = VectorStore(openai_client)
        all_docs = self._store.get_all_documents()
        bm25_index = BM25Index(all_docs)
        self._searcher = _build_searcher(self._store, bm25_index, cfg)
        self._hierarchical = cfg.get("hierarchical_retrieval", {}).get("enabled", True)

        self._analyzer = QuestionAnalyzer(openai_client, cfg)
        self._decomposer = QuestionDecomposer(openai_client, cfg)
        self._planner = SearchPlanner()
        self._validator = CoverageValidator(openai_client, cfg)
        self._responder = ResponseGenerator(openai_client, cfg)
        self._memory = ConversationMemory(cfg.get("memory", {}).get("max_turns", 10))

        mode = "Hiérarchique" if self._hierarchical else "Hybride plat (fallback)"
        logger.info(f"DocumentAssistant prêt — mode={mode}")

    def answer(self, question: str, is_clarification_response: bool = False) -> dict:
        """
        Traite une question utilisateur via la chaîne agentic complète.

        Returns:
            Dictionnaire avec les clés :
              type          : "answer" | "clarification" | "error"
              answer        : str (réponse générée)
              question      : str (question de clarification) ou None
              sources       : list[dict] (chunks utilisés)
              warnings      : list[str] (avertissements PII, OCR, troncature)
              coverage      : "complete" | "partial" | "absent" | "error"
              analysis      : dict (type de question, termes clés, ambiguïté)
              plan          : dict (requêtes de recherche, top_k)
              sub_questions : list[str] (sous-questions générées par décomposition)
              latency_ms    : dict (temps par étape en millisecondes)
              token_usage   : dict | None (consommation tokens OpenAI)
              embed_cache   : str (statistiques du cache d'embeddings)
              section_info  : dict (statistiques de diversité des sections)
        """
        t_start = time.monotonic()
        latency: dict[str, int] = {}
        logger.info(f">> Question : {question} (clarification={is_clarification_response})")

        # ── Étape 1 : Validation et sanitisation ─────────────────────────────
        try:
            question, input_warnings = _sanitize_question(question)
        except ValueError as ve:
            return {
                "type": "error",
                "answer": str(ve),
                "question": None,
                "sources": [],
                "warnings": [str(ve)],
                "coverage": "error",
                "analysis": {},
                "plan": None,
                "sub_questions": [],
                "latency_ms": {},
                "token_usage": None,
                "embed_cache": "",
                "section_info": {},
            }

        # ── Étape 2 : Analyse de la question ─────────────────────────────────
        t0 = time.monotonic()
        memory_context = self._memory.get_context_summary()

        if is_clarification_response:
            memory_context = (
                memory_context
                + "\nClarification apportée par l'utilisateur : "
                + question
            )

        analysis = self._analyzer.analyze(question, memory_context)
        latency["analyzer_ms"] = int((time.monotonic() - t0) * 1000)

        # ── Étape 3 : Détection d'ambiguïté ──────────────────────────────────
        if not is_clarification_response and analysis.get("is_ambiguous") and analysis.get("clarification_question"):
            logger.info("Ambiguïté détectée — retour d'une question de clarification")
            return {
                "type": "clarification",
                "answer": None,
                "question": analysis["clarification_question"],
                "sources": [],
                "warnings": input_warnings,
                "coverage": None,
                "analysis": analysis,
                "plan": None,
                "sub_questions": [],
                "latency_ms": latency,
                "token_usage": None,
                "embed_cache": self._store.cache_info(),
                "section_info": {},
            }

        # ── Étape 4 : Décomposition des questions complexes ───────────────────
        q_type = analysis.get("question_type", "general")
        sub_questions: list[str] = []

        if self._decomposer.should_decompose(q_type):
            t0 = time.monotonic()
            decomp = self._decomposer.decompose(question)
            latency["decomposer_ms"] = int((time.monotonic() - t0) * 1000)
            if decomp.get("needs_decomposition"):
                sub_questions = decomp.get("sub_questions", [])
                logger.info(f"Décomposée en {len(sub_questions)} sous-questions")

        # ── Étape 5 : Plan de recherche ───────────────────────────────────────
        plan = self._planner.plan(analysis, question)
        top_k = plan.get("top_k", 8)

        # ── Étape 6 : Recherche documentaire ─────────────────────────────────
        t0 = time.monotonic()
        all_chunks: dict[str, dict] = {}
        section_info: dict = {}

        def _search(query: str, n: int) -> list[dict]:
            """Lance la recherche selon le mode actif (hiérarchique ou plat)."""
            if self._hierarchical:
                return self._searcher.search(
                    query=query,
                    n_results=n,
                    question_type=q_type,
                )
            return self._searcher.search(query=query, n_results=n)

        # Recherche sur les requêtes du plan principal
        for query in plan["search_queries"]:
            for r in _search(query, top_k):
                cid = r["id"]
                score = r.get("final_score", r.get("hybrid_score", 0.0))
                if cid not in all_chunks or score > all_chunks[cid].get("final_score", all_chunks[cid].get("hybrid_score", 0.0)):
                    all_chunks[cid] = r

        # Recherche complémentaire sur les sous-questions (décomposition)
        sub_k = min(top_k, 10)
        for sq in sub_questions:
            for r in _search(sq, sub_k):
                cid = r["id"]
                score = r.get("final_score", r.get("hybrid_score", 0.0))
                if cid not in all_chunks or score > all_chunks[cid].get("final_score", all_chunks[cid].get("hybrid_score", 0.0)):
                    all_chunks[cid] = r

        # Tri final par score décroissant et sélection des top_k chunks
        chunks = sorted(
            all_chunks.values(),
            key=lambda x: x.get("final_score", x.get("hybrid_score", 0.0)),
            reverse=True,
        )[:top_k]

        latency["search_ms"] = int((time.monotonic() - t0) * 1000)

        if self._hierarchical:
            distinct_sections = len({
                c.get("metadata", {}).get("section_path", "?") for c in chunks
            })
            structural_neighbors = sum(1 for c in chunks if c.get("is_structural_neighbor"))
            section_info = {
                "distinct_sections": distinct_sections,
                "structural_neighbors_added": structural_neighbors,
                "hierarchical_active": True,
            }
            logger.info(
                f"Récupéré {len(chunks)} chunks "
                f"(top_k={top_k}, sections={distinct_sections}, "
                f"voisins={structural_neighbors}, sous-questions={len(sub_questions)})"
            )
        else:
            logger.info(
                f"Récupéré {len(chunks)} chunks uniques "
                f"(top_k={top_k}, sous-questions={len(sub_questions)})"
            )

        # ── Étape 7 : Validation de la couverture ─────────────────────────────
        t0 = time.monotonic()
        # Les questions "lookup" sont évaluées comme des questions "factual" côté validateur
        validation_q_type = "factual" if q_type == "lookup" else q_type

        coverage = self._validator.validate(
            question=question,
            chunks=chunks,
            question_type=validation_q_type,
        )
        latency["validator_ms"] = int((time.monotonic() - t0) * 1000)

        # Étape 7b : Re-application du boost structurel si couverture partielle
        if (
            self._hierarchical
            and coverage.get("coverage") == "partial"
            and not any(c.get("is_structural_neighbor") for c in chunks)
        ):
            cfg_live = get_config()
            sb = cfg_live.get("structural_boost", {})
            if sb.get("enabled", True):
                from retrieval.structural_boost import apply_structural_boost
                logger.info("Couverture partielle → re-application du boost structurel")
                chunks = apply_structural_boost(
                    chunks=chunks,
                    vector_store=self._store,
                    top_k=top_k,
                    neighbor_chunks=sb.get("neighbor_chunks", 1),
                    neighbor_sections=sb.get("neighbor_sections", 1),
                    weight=sb.get("weight", 0.1),
                )
                section_info["structural_boost_on_partial"] = True

        # ── Étape 8 : Génération de la réponse ────────────────────────────────
        t0 = time.monotonic()
        memory_messages = self._memory.get_messages_for_llm()
        result = self._responder.generate(question, chunks, coverage, memory_messages, q_type)
        latency["responder_ms"] = int((time.monotonic() - t0) * 1000)

        # ── Étape 9 : Mise à jour de la mémoire conversationnelle ─────────────
        self._memory.add_turn(question, result["answer"], analysis)

        # Assemblage de la réponse finale
        latency["total_ms"] = int((time.monotonic() - t_start) * 1000)
        result["type"] = "answer"
        result["analysis"] = analysis
        result["plan"] = plan
        result["sub_questions"] = sub_questions
        result["latency_ms"] = latency
        result["embed_cache"] = self._store.cache_info()
        result["section_info"] = section_info
        result.setdefault("warnings", [])
        result["warnings"].extend(input_warnings)

        # Avertissement pour les documents à forte proportion OCR
        low_ocr_sources = list(dict.fromkeys(
            c["metadata"].get("source", "?")
            for c in chunks
            if float(c["metadata"].get("ocr_ratio", 0.0)) > 0.6
        ))
        if low_ocr_sources:
            result["warnings"].append(
                f"Document(s) à forte proportion OCR (fiabilité réduite) : "
                f"{', '.join(low_ocr_sources[:3])}"
            )

        logger.info(
            f"<< Couverture={result['coverage']} sources={len(result['sources'])} "
            f"sous-questions={len(sub_questions)} total={latency['total_ms']}ms"
        )
        return result

    def reset_memory(self) -> None:
        """Efface la mémoire conversationnelle de la session."""
        self._memory.clear()
        logger.info("Mémoire conversationnelle réinitialisée")

    def memory_turn_count(self) -> int:
        """Retourne le nombre d'échanges stockés en mémoire."""
        return self._memory.turn_count()

    def collection_count(self) -> int:
        """Retourne le nombre total de chunks dans l'index ChromaDB."""
        return self._store.collection_count()

    def list_sources(self) -> list[str]:
        """Retourne la liste des fichiers source indexés."""
        return self._store.list_sources()
