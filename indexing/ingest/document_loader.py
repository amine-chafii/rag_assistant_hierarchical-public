from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from core.logger import get_logger
from core.config import get_config

logger = get_logger(__name__)


@dataclass
class DocumentMeta:
    filename: str
    filepath: str
    category: str
    version: str = "unknown"
    date: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    size_bytes: int = 0


def load_documents(uploaded_files: list, category_override: dict = None) -> list:
    cfg = get_config()
    temp_dir = Path(cfg["pipeline"]["temp_dir"])
    temp_dir.mkdir(parents=True, exist_ok=True)
    default_category = cfg.get("document", {}).get("default_category", "Général")

    docs = []
    for f in uploaded_files:
        dest = temp_dir / f.name
        with open(dest, "wb") as out:
            out.write(f.getvalue())

        override = (category_override or {}).get(f.name)
        category = override if override and override != "Auto" else default_category

        meta = DocumentMeta(
            filename=f.name,
            filepath=str(dest),
            category=category,
            size_bytes=dest.stat().st_size,
        )
        logger.info(f"Loaded: {f.name} | category={category} | size={meta.size_bytes}B")
        docs.append(meta)

    return docs
