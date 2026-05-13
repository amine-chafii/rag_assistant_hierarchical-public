"""
Build a flat list of SectionDoc objects from a chunk list.

One SectionDoc per distinct (source, section_path) pair. The representative
text is the concatenation of the first N chunks in the section, capped at
section_repr_max_tokens (config).  This text is what gets embedded and stored
in the chroma_sections collection for two-stage retrieval.
"""

import hashlib
from dataclasses import dataclass, field
from typing import List

import tiktoken

from core.config import get_config
from core.logger import get_logger

logger = get_logger(__name__)

_ENCODING = tiktoken.get_encoding("cl100k_base")


@dataclass
class SectionDoc:
    section_id: str           # stable hash(source + section_path)
    section_path: str         # "1.2.3" or slug
    section_title: str        # full original title
    source: str               # source filename
    pages: str                # "3" or "3-7"
    chunk_count: int
    representative_text: str  # first N chunks concat, capped at max_tokens


def _count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def _truncate_tokens(text: str, max_tokens: int) -> str:
    tokens = _ENCODING.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return _ENCODING.decode(tokens[:max_tokens])


def _make_section_id(source: str, section_path: str) -> str:
    raw = f"{source}::{section_path}"
    return "sec_" + hashlib.sha1(raw.encode()).hexdigest()[:16]


def build_sections(chunks: list, doc_meta) -> List[SectionDoc]:
    """
    Group chunks by section_path, build one SectionDoc per section.

    chunks: list of Chunk objects (from semantic_chunker.chunk_document)
    doc_meta: DocumentMeta
    """
    cfg = get_config()
    max_tokens = cfg.get("hierarchical_retrieval", {}).get("section_repr_max_tokens", 600)

    # Group chunks by section_path preserving order
    groups: dict[str, list] = {}
    for chunk in chunks:
        sp = chunk.metadata.get("section_path", "")
        if not sp:
            sp = "document"
        if sp not in groups:
            groups[sp] = []
        groups[sp].append(chunk)

    sections: List[SectionDoc] = []

    for section_path, group in groups.items():
        section_title = group[0].section
        pages_set = sorted({c.page_num for c in group})
        if len(pages_set) == 1:
            pages_str = str(pages_set[0])
        else:
            pages_str = f"{pages_set[0]}-{pages_set[-1]}"

        # Build representative text from first 3 chunks, capped at max_tokens
        repr_parts = []
        token_budget = max_tokens
        for chunk in group[:3]:
            if token_budget <= 0:
                break
            text = chunk.text.strip()
            tok = _count_tokens(text)
            if tok <= token_budget:
                repr_parts.append(text)
                token_budget -= tok
            else:
                repr_parts.append(_truncate_tokens(text, token_budget))
                token_budget = 0

        representative_text = "\n\n".join(repr_parts).strip()
        if not representative_text:
            representative_text = section_title

        sections.append(SectionDoc(
            section_id=_make_section_id(doc_meta.filename, section_path),
            section_path=section_path,
            section_title=section_title,
            source=doc_meta.filename,
            pages=pages_str,
            chunk_count=len(group),
            representative_text=representative_text,
        ))

    logger.info(
        f"  section_builder: {len(sections)} sections built from {len(chunks)} chunks "
        f"for '{doc_meta.filename}'"
    )
    return sections
