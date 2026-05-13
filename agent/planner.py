from core.logger import get_logger
from core.config import get_config

logger = get_logger(__name__)

# Default top_k per question type — all overridable in settings.yaml under question_type_top_k
_DEFAULT_TOP_K: dict[str, int] = {
    "lookup": 5,
    "factual": 8,
    "definition": 6,
    "general": 8,
    "procedural": 10,
    "comparative": 12,
    "synthesis": 15,
    "comparison_structured": 15,
    "exceptions_limits": 10,
    "temporal_or_versioned": 10,
}


class SearchPlanner:
    """Step 5 of the agentic chain (deterministic, no LLM).

    Builds a concrete search plan from analyzer output:
    - primary reformulated query + key-term fallback query
    - dynamic top_k based on question type (loaded from settings.yaml)

    The top_k is passed to HybridSearcher so that complex multi-document
    questions (synthesis, comparison_structured) retrieve more candidates.
    """

    def __init__(self) -> None:
        cfg = get_config()
        # Merge defaults with any overrides from settings.yaml
        self._type_top_k: dict[str, int] = {
            **_DEFAULT_TOP_K,
            **cfg.get("question_type_top_k", {}),
        }

    def plan(self, analysis: dict, original_question: str) -> dict:
        reformulated = analysis.get("reformulated_query") or original_question
        key_terms = analysis.get("key_terms", [])
        q_type = analysis.get("question_type", "general")

        queries: list[str] = [reformulated]
        if key_terms:
            term_query = " ".join(key_terms)
            if term_query != reformulated:
                queries.append(term_query)

        top_k = self._type_top_k.get(q_type, 8)

        plan = {
            "search_queries": queries,
            "primary_query": reformulated,
            "question_type": q_type,
            "top_k": top_k,
        }
        logger.info(f"Plan -> queries={queries} top_k={top_k} type={q_type}")
        return plan
