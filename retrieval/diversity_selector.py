"""
Section-diversity-aware chunk selection.

Algorithm:
  1. Group chunks by section_path.
  2. Order sections by their best chunk's hybrid_score (desc).
  3. Round-robin: pick the best chunk from each of the top min_sections sections.
  4. Fill remaining slots (up to top_k) with the best remaining chunks regardless of section.
  5. Final sort by hybrid_score before returning.

This guarantees at least min_sections different sections in the result set,
preventing 15 consecutive chunks from the same chapter in synthesis queries.
"""

from core.logger import get_logger

logger = get_logger(__name__)


def select_diverse_chunks(
    chunks: list[dict],
    top_k: int,
    min_sections: int = 2,
) -> list[dict]:
    """
    Return up to top_k chunks with at least min_sections distinct sections represented.

    chunks: already-ranked list (hybrid_score desc) from the merged search pool.
    """
    if not chunks:
        return []

    if top_k <= 0:
        return []

    # ── 1. Group by section_path ──────────────────────────────────────────────
    by_section: dict[str, list[dict]] = {}
    for c in sorted(chunks, key=lambda x: x.get("hybrid_score", 0.0), reverse=True):
        sp = c.get("metadata", {}).get("section_path", "__unknown__")
        by_section.setdefault(sp, []).append(c)

    unique_sections = len(by_section)
    effective_min = min(min_sections, unique_sections)

    # ── 2. Order sections by best-chunk score ─────────────────────────────────
    section_order = sorted(
        by_section.keys(),
        key=lambda k: by_section[k][0].get("hybrid_score", 0.0),
        reverse=True,
    )

    selected: list[dict] = []
    selected_ids: set[str] = set()

    # ── 3. Round-robin phase: 1 chunk from each top section ───────────────────
    for sp in section_order[:effective_min]:
        if by_section[sp]:
            best = by_section[sp].pop(0)
            selected.append(best)
            selected_ids.add(best["id"])

    # ── 4. Fill remaining with best scores ────────────────────────────────────
    all_remaining: list[dict] = []
    for chunks_list in by_section.values():
        all_remaining.extend(chunks_list)
    all_remaining.sort(key=lambda x: x.get("hybrid_score", 0.0), reverse=True)

    for c in all_remaining:
        if len(selected) >= top_k:
            break
        if c["id"] not in selected_ids:
            selected.append(c)
            selected_ids.add(c["id"])

    # ── 5. Final sort ─────────────────────────────────────────────────────────
    selected.sort(key=lambda x: x.get("hybrid_score", 0.0), reverse=True)

    sections_in_result = len({
        c.get("metadata", {}).get("section_path", "?") for c in selected
    })
    logger.info(
        f"  diversity_selector: {len(selected)}/{top_k} chunks, "
        f"{sections_in_result} distinct sections (min={effective_min})"
    )
    return selected[:top_k]


def count_distinct_sections(chunks: list[dict]) -> int:
    return len({c.get("metadata", {}).get("section_path", "") for c in chunks})
