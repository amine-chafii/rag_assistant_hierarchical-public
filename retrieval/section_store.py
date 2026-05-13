"""
SectionStore — ChromaDB collection for the section-level index (chroma_sections).

Each document in this collection represents one section of a PDF:
  - id            : stable hash (sec_<sha1>)
  - document      : representative_text (first ~3 chunks, up to max_tokens)
  - metadata      : source, section_path, section_title, pages, chunk_count
  - embedding     : text-embedding-3-small on representative_text

Used by HierarchicalSearcher at Step 1 to identify candidate sections before
fetching chunks filtered to those sections at Step 2.
"""

import time
import functools

import chromadb
from openai import OpenAI

from core.config import get_config, get_openai_client
from core.logger import get_logger
from indexing.section_builder import SectionDoc

logger = get_logger(__name__)

_EMBED_CACHE_SIZE = 128


class SectionStore:
    """ChromaDB interface for the section-level index."""

    def __init__(self, openai_client: OpenAI = None) -> None:
        cfg = get_config()
        self._openai = openai_client or get_openai_client()
        self._embed_model: str = cfg["openai"]["embedding_model"]

        hr_cfg = cfg.get("hierarchical_retrieval", {})
        self._collection_name: str = hr_cfg.get("section_collection", "chroma_sections")
        persist_path: str = cfg["chromadb"]["persist_path"]

        self._batch_size: int = cfg["pipeline"].get("batch_size", 50)
        self._retries: int = cfg["pipeline"].get("embedding_retries", 3)
        self._retry_wait: int = cfg["pipeline"].get("embedding_retry_wait", 2)

        self._chroma = chromadb.PersistentClient(path=persist_path)
        self._collection = self._chroma.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        self._cached_embed = functools.lru_cache(maxsize=_EMBED_CACHE_SIZE)(
            self._call_embed_api
        )

        logger.info(
            f"SectionStore ready — collection='{self._collection_name}' "
            f"sections={self._collection.count()}"
        )

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _call_embed_api(self, text: str) -> tuple[float, ...]:
        resp = self._openai.embeddings.create(model=self._embed_model, input=[text])
        return tuple(resp.data[0].embedding)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        attempt = 0
        last_error = None
        while attempt < self._retries:
            try:
                resp = self._openai.embeddings.create(model=self._embed_model, input=texts)
                return [item.embedding for item in resp.data]
            except Exception as exc:
                attempt += 1
                last_error = exc
                if attempt < self._retries:
                    wait = self._retry_wait * (2 ** (attempt - 1))
                    logger.warning(f"SectionStore embed retry {attempt}/{self._retries} in {wait}s: {exc}")
                    time.sleep(wait)
        raise RuntimeError(f"Section embedding failed after {self._retries} attempts: {last_error}")

    def embed_query(self, text: str) -> list[float]:
        return list(self._cached_embed(text))

    # ── Write ─────────────────────────────────────────────────────────────────

    def delete_by_source(self, source: str) -> None:
        """Remove all sections for a given source file (idempotent re-index)."""
        try:
            existing = self._collection.get(
                where={"source": {"$eq": source}}, include=[]
            )
            if existing["ids"]:
                self._collection.delete(ids=existing["ids"])
                logger.info(f"  SectionStore: deleted {len(existing['ids'])} sections for '{source}'")
        except Exception as e:
            logger.warning(f"  SectionStore.delete_by_source error: {e}")

    def write(self, sections: list[SectionDoc]) -> int:
        """Embed and upsert sections. Returns number written."""
        if not sections:
            return 0

        source = sections[0].source
        self.delete_by_source(source)

        ids = [s.section_id for s in sections]
        texts = [s.representative_text for s in sections]
        metadatas = [
            {
                "source": s.source,
                "section_path": s.section_path,
                "section_title": s.section_title,
                "pages": s.pages,
                "chunk_count": s.chunk_count,
            }
            for s in sections
        ]

        total = 0
        for i in range(0, len(ids), self._batch_size):
            b_ids = ids[i:i + self._batch_size]
            b_texts = texts[i:i + self._batch_size]
            b_metas = metadatas[i:i + self._batch_size]
            embeddings = self._embed_batch(b_texts)
            self._collection.upsert(
                ids=b_ids,
                embeddings=embeddings,
                documents=b_texts,
                metadatas=b_metas,
            )
            total += len(b_ids)

        logger.info(f"  SectionStore: {total} sections written for '{source}'")
        return total

    # ── Read ──────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_s: int = 5,
        source_filter: list[str] | None = None,
    ) -> list[dict]:
        """Vector search over sections. Returns list of section dicts with metadata."""
        total = self._collection.count()
        if total == 0:
            return []

        embedding = self.embed_query(query)
        safe_n = min(top_s * 3, total)  # over-fetch for source filtering

        where = None
        if source_filter:
            where = {"source": {"$in": source_filter}}

        kwargs: dict = dict(
            query_embeddings=[embedding],
            n_results=safe_n,
            include=["documents", "metadatas", "distances"],
        )
        if where:
            kwargs["where"] = where

        try:
            results = self._collection.query(**kwargs)
        except Exception as e:
            logger.error(f"SectionStore.search error: {e}")
            return []

        sections = []
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            sections.append({
                "id": results["ids"][0][i],
                "text": doc,
                "metadata": meta,
                "section_path": meta.get("section_path", ""),
                "section_title": meta.get("section_title", ""),
                "source": meta.get("source", ""),
                "vector_score": 1.0 - distance,
            })

        return sections[:top_s]

    def get_all_sections(self) -> list[dict]:
        """Return all sections (used to build BM25 index over sections)."""
        result = self._collection.get(include=["documents", "metadatas"])
        return [
            {
                "id": result["ids"][i],
                "text": doc,
                "metadata": result["metadatas"][i],
                "section_path": result["metadatas"][i].get("section_path", ""),
                "section_title": result["metadatas"][i].get("section_title", ""),
                "source": result["metadatas"][i].get("source", ""),
            }
            for i, doc in enumerate(result["documents"])
        ]

    def collection_count(self) -> int:
        return self._collection.count()
