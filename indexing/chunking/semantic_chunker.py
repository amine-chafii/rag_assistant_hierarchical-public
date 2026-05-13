import re
import tiktoken
from dataclasses import dataclass, field
from core.logger import get_logger
from core.config import get_config

logger = get_logger(__name__)

# Matches numbered sections (1., 1.1, 2.3.4) or ALL-CAPS titles (min 8 chars)
_SECTION_RE = re.compile(
    r"^(\d+(?:\.\d+)*\s+[A-ZÀÂÉÈÊËÎÏÔÙÛÜÇ].{4,}|[A-ZÀÂÉÈÊËÎÏÔÙÛÜÇ][A-ZÀÂÉÈÊËÎÏÔÙÛÜÇ\s\-]{7,})$",
    re.MULTILINE,
)

_ENCODING = tiktoken.get_encoding("cl100k_base")

# Extracts numeric prefix from a section title, e.g. "1.2.3 Architecture" → "1.2.3"
_SECTION_PATH_RE = re.compile(r"^(\d+(?:\.\d+)*)")


def _extract_section_path(title: str) -> str:
    """Return the numeric path of a section title, or a normalized slug for ALL-CAPS titles."""
    m = _SECTION_PATH_RE.match(title.strip())
    if m:
        return m.group(1)
    slug = re.sub(r"[^\w]+", "_", title.strip().lower())[:40].strip("_")
    return slug or "section"


@dataclass
class Chunk:
    text: str
    page_num: int
    section: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


def _count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def _split_by_tokens(text: str, chunk_size: int, overlap: int) -> list:
    tokens = _ENCODING.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunks.append(_ENCODING.decode(tokens[start:end]))
        if end == len(tokens):
            break
        start += chunk_size - overlap
    return chunks


def _tail_tokens(text: str, n: int) -> str:
    """Return the last n tokens of text decoded back to string."""
    tokens = _ENCODING.encode(text)
    if len(tokens) <= n:
        return text
    return _ENCODING.decode(tokens[-n:]).strip()


def _split_into_sections(full_text: str, section_overlap_tokens: int = 0) -> list:
    """Returns list of (title, body) tuples.

    When section_overlap_tokens > 0, the body of each section (except the first)
    is prefixed with the last section_overlap_tokens tokens of the previous section.
    This ensures queries straddling section boundaries can still retrieve context
    without adding extra chunks.
    """
    matches = list(_SECTION_RE.finditer(full_text))
    if not matches:
        return [("Document", full_text)]

    raw_sections = []
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        title = match.group().strip()
        body = full_text[start:end].strip()
        if body:
            raw_sections.append((title, body))

    if section_overlap_tokens <= 0 or len(raw_sections) <= 1:
        return raw_sections

    result = [raw_sections[0]]
    for i in range(1, len(raw_sections)):
        title, body = raw_sections[i]
        prev_body = raw_sections[i - 1][1]
        tail = _tail_tokens(prev_body, section_overlap_tokens)
        if tail:
            # Prefix body with tail of previous section, clearly delimited
            body = f"[…fin de section : {raw_sections[i - 1][0]}]\n{tail}\n\n{body}"
        result.append((title, body))

    return result


def _build_page_map(pages: list) -> tuple:
    """Returns (full_text, page_map) where page_map maps char ranges to page numbers."""
    parts = []
    page_map = []
    offset = 0
    for page in pages:
        text = page.native_text.strip()
        if text:
            parts.append(text)
            page_map.append((offset, offset + len(text), page.page_num))
            offset += len(text) + 2
    return "\n\n".join(parts), page_map


def _resolve_page(text_fragment: str, full_text: str, page_map: list) -> int:
    pos = full_text.find(text_fragment[:60])
    if pos == -1:
        return page_map[-1][2] if page_map else 1
    for start, end, pn in page_map:
        if start <= pos <= end:
            return pn
    return page_map[-1][2] if page_map else 1


def _build_ocr_page_map(pages: list) -> dict:
    """Maps page_num -> (ocr_ratio, ocr_confidence) for metadata injection."""
    return {
        p.page_num: (
            round(p.ocr_ratio, 3),
            round(p.ocr_confidence, 3),
        )
        for p in pages
    }


def chunk_document(pages: list, doc_meta) -> list:
    cfg = get_config()["chunking"]
    chunk_size = cfg.get("chunk_size", 800)
    overlap = cfg.get("chunk_overlap", 100)
    min_size = cfg.get("min_chunk_size", 100)
    section_overlap_tokens = cfg.get("section_overlap_tokens", 50)

    full_text, page_map = _build_page_map(pages)
    ocr_page_map = _build_ocr_page_map(pages)
    sections = _split_into_sections(full_text, section_overlap_tokens)

    all_chunks = []
    chunk_index = 0

    for title, body in sections:
        section_path = _extract_section_path(title)
        sub_texts: list[str] = []
        if _count_tokens(body) <= chunk_size:
            if _count_tokens(body) >= min_size:
                sub_texts = [body]
        else:
            sub_texts = [
                s for s in _split_by_tokens(body, chunk_size, overlap)
                if _count_tokens(s) >= min_size
            ]

        for section_chunk_index, sub in enumerate(sub_texts):
            page_num = _resolve_page(sub, full_text, page_map)
            ocr_ratio, ocr_confidence = ocr_page_map.get(page_num, (0.0, 1.0))
            all_chunks.append(Chunk(
                text=sub,
                page_num=page_num,
                section=title,
                chunk_index=chunk_index,
                metadata={
                    "ocr_ratio": ocr_ratio,
                    "ocr_confidence": ocr_confidence,
                    "section_path": section_path,
                    "section_chunk_index": section_chunk_index,
                },
            ))
            chunk_index += 1

    logger.info(f"  Chunked into {len(all_chunks)} chunks ({len(sections)} section(s) detected)")
    return all_chunks
