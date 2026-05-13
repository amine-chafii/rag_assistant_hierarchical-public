from pathlib import Path
from datetime import datetime
import tiktoken
from core.logger import get_logger
from core.config import get_config

logger = get_logger(__name__)

_ENCODING = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def export_markdown(chunks: list, doc_meta) -> Path:
    """Write a structured Markdown file for doc_meta from its chunks. Returns the generated path."""
    cfg = get_config()
    md_dir = Path(cfg.get("export", {}).get("markdown_dir", "./data/markdown"))
    md_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(doc_meta.filename).stem
    safe_stem = "".join(c if c.isalnum() or c in "-_. " else "_" for c in stem).strip()
    out_path = md_dir / f"{safe_stem}.md"

    lines: list[str] = []

    lines += [
        "---",
        f"source: {doc_meta.filename}",
        f"category: {doc_meta.category}",
        f"version: {doc_meta.version}",
        f"date: {doc_meta.date}",
        f"exported_at: {datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}",
        f"total_chunks: {len(chunks)}",
        "---",
        "",
        f"# {doc_meta.filename}",
        "",
        f"> **Catégorie** : {doc_meta.category} · **Version** : {doc_meta.version} · "
        f"**Date** : {doc_meta.date} · **Chunks** : {len(chunks)}",
        "",
    ]

    current_section: str | None = None

    for chunk in chunks:
        section = chunk.section or "Document"

        if section != current_section:
            current_section = section
            lines += [f"## {section}", ""]

        token_count = _count_tokens(chunk.text)
        lines += [
            f"**Chunk {chunk.chunk_index + 1} · Page {chunk.page_num} · {token_count} tokens**",
            "",
            chunk.text.strip(),
            "",
            "---",
            "",
        ]

    content = "\n".join(lines)
    out_path.write_text(content, encoding="utf-8")

    logger.info(f"  Markdown exported -> {out_path} ({len(chunks)} chunks)")
    return out_path
