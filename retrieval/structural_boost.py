"""
Structural boost — enrich retrieved chunks with document-structure neighbors.

Two boost types:
  A. Chunk neighbors  : for each selected chunk, add chunk_index ± N in same section.
  B. Section neighbors: if a section is selected, add first chunk of adjacent sections
                        (identified by numeric path proximity: "1.2" → "1.1" + "1.3").

Activation logic (checked by HierarchicalSearcher before calling apply()):
  - question type ∈ BOOST_TRIGGERS
  - OR distinct sections in current result < min_sections
  - OR coverage = "partial" (post-validation hook, not used here — handled in orchestrator)

Reranking formula:
  final_score = (1 - weight) * hybrid_score + weight * structural_score
  where structural_score = 1.0 for added neighbor chunks, 0.0 for original chunks.

This gives neighbor chunks a small but consistent boost that pulls them into the
final top_k when the original hybrid pool is exhausted or thin.
"""

import re
from core.logger import get_logger

logger = get_logger(__name__)

BOOST_TRIGGERS: frozenset[str] = frozenset({
    "synthesis",
    "comparison_structured",
    "temporal_or_versioned",
    "exceptions_limits",
})


# ── Section-path arithmetic ───────────────────────────────────────────────────

def _parse_numeric_path(path: str) -> tuple[int, ...] | None:
    """Parse "1.2.3" → (1, 2, 3). Returns None for slug paths."""
    if re.fullmatch(r"\d+(\.\d+)*", path):
        return tuple(int(p) for p in path.split("."))
    return None


def _adjacent_paths(path: str, distance: int = 1) -> list[str]:
    """
    Return section paths adjacent to `path` at the same depth.
    E.g., "1.2" → ["1.1", "1.3"] for distance=1.
    Only numeric paths are supported; slug paths yield an empty list.
    """
    parsed = _parse_numeric_path(path)
    if not parsed or distance <= 0:
        return []

    result = []
    last = parsed[-1]
    prefix = parsed[:-1]

    for delta in range(-distance, distance + 1):
        if delta == 0:
            continue
        neighbor_last = last + delta
        if neighbor_last < 1:
            continue
        neighbor = ".".join(str(x) for x in (*prefix, neighbor_last))
        result.append(neighbor)

    return result


# ── Should-apply guard ────────────────────────────────────────────────────────

def should_apply_boost(
    q_type: str,
    chunks: list[dict],
    min_sections: int,
    coverage: str | None = None,
) -> bool:
    if q_type in BOOST_TRIGGERS:
        return True
    if coverage == "partial":
        return True
    sections = {c.get("metadata", {}).get("section_path", "") for c in chunks}
    if len(sections) < min_sections:
        return True
    return False


# ── Main apply function ───────────────────────────────────────────────────────

def apply_structural_boost(
    chunks: list[dict],
    vector_store,               # VectorStore — for neighbor lookups
    top_k: int,
    neighbor_chunks: int = 1,
    neighbor_sections: int = 1,
    weight: float = 0.1,
) -> list[dict]:
    """
    Add structural neighbors to `chunks`, rerank, return top_k.

    chunks: current top_k result (hybrid_score already computed).
    vector_store: VectorStore instance with get_chunks_by_indices() + get_chunks_by_section().
    """
    if not chunks:
        return chunks

    existing_ids: set[str] = {c["id"] for c in chunks}
    additions: dict[str, dict] = {}   # id → chunk

    # Collect (source, section_path) combos already selected
    selected_sections: set[tuple[str, str]] = {
        (c.get("metadata", {}).get("source", ""),
         c.get("metadata", {}).get("section_path", ""))
        for c in chunks
    }

    # ── A. Chunk neighbors (same section, chunk_index ± N) ─────────────────
    if neighbor_chunks > 0:
        # Group requests by source to batch the ChromaDB queries
        source_to_indices: dict[str, set[int]] = {}
        for c in chunks:
            meta = c.get("metadata", {})
            src = meta.get("source", "")
            idx = int(meta.get("chunk_index", 0))
            for delta in range(-neighbor_chunks, neighbor_chunks + 1):
                if delta == 0:
                    continue
                neighbor_idx = idx + delta
                if neighbor_idx >= 0:
                    source_to_indices.setdefault(src, set()).add(neighbor_idx)

        for src, indices in source_to_indices.items():
            neighbor_chunks_result = vector_store.get_chunks_by_indices(src, list(indices))
            for nc in neighbor_chunks_result:
                if nc["id"] not in existing_ids and nc["id"] not in additions:
                    additions[nc["id"]] = nc

    # ── B. Section neighbors (adjacent section_path) ────────────────────────
    if neighbor_sections > 0:
        for src, sp in selected_sections:
            adj_paths = _adjacent_paths(sp, distance=neighbor_sections)
            for adj_path in adj_paths:
                if (src, adj_path) not in selected_sections:
                    neighbor_section_chunks = vector_store.get_chunks_by_section(src, adj_path, limit=3)
                    for nc in neighbor_section_chunks[:1]:  # only first chunk of adj section
                        if nc["id"] not in existing_ids and nc["id"] not in additions:
                            additions[nc["id"]] = nc

    if not additions:
        logger.debug("  structural_boost: no neighbors found, returning original chunks")
        return chunks

    logger.info(
        f"  structural_boost: {len(additions)} neighbor chunks added "
        f"(chunk_neighbors={neighbor_chunks}, section_neighbors={neighbor_sections})"
    )

    # ── Reranking: final_score = (1-w)*hybrid + w*structural ────────────────
    # Original chunks: structural_score = 0.0 → slight penalty preserves their rank
    # Neighbor chunks: structural_score = 1.0 → boosts them into consideration
    all_candidates = []

    for c in chunks:
        c["final_score"] = (1.0 - weight) * c.get("hybrid_score", 0.0)
        all_candidates.append(c)

    for nc in additions.values():
        nc["final_score"] = (1.0 - weight) * nc.get("hybrid_score", 0.0) + weight
        nc["is_structural_neighbor"] = True
        all_candidates.append(nc)

    all_candidates.sort(key=lambda x: x["final_score"], reverse=True)

    result = all_candidates[:top_k]

    neighbors_included = sum(1 for c in result if c.get("is_structural_neighbor"))
    logger.info(
        f"  structural_boost: {neighbors_included} neighbor chunk(s) promoted into top_{top_k}"
    )
    return result
