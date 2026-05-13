"""
VectorStore — Interface unifiée vers ChromaDB pour la collection de chunks.

Chemin d'écriture : génération d'embeddings par lots + upsert idempotent.
Chemin de lecture : recherche par similarité vectorielle + récupération complète pour BM25.

Cache LRU (256 entrées) sur les embeddings de requête pour éviter les appels
redondants à l'API OpenAI lors des sessions de chat.

Métadonnées stockées par chunk :
  - source, category, page, section, chunk_index
  - enriched, enriched_reason  — trace de l'enrichissement LLM
  - ocr_ratio, ocr_confidence  — qualité de l'OCR par chunk
  - section_path, section_chunk_index  — position dans la hiérarchie documentaire
"""

import time
import functools

import chromadb
from openai import OpenAI

from core.config import get_config, get_openai_client
from core.logger import get_logger

logger = get_logger(__name__)

# Taille du cache LRU pour les embeddings de requête
_EMBED_CACHE_SIZE = 256


class VectorStore:
    """Interface ChromaDB unifiée — lecture et écriture dans la même collection."""

    def __init__(self, openai_client: OpenAI = None) -> None:
        cfg = get_config()
        self._openai = openai_client or get_openai_client()
        self._embed_model: str = cfg["openai"]["embedding_model"]
        self._batch_size: int = cfg["pipeline"].get("batch_size", 50)
        self._retries: int = cfg["pipeline"].get("embedding_retries", 3)
        self._retry_wait: int = cfg["pipeline"].get("embedding_retry_wait", 2)

        persist_path = cfg["chromadb"]["persist_path"]
        coll_name = cfg["chromadb"]["collection_name"]

        self._chroma = chromadb.PersistentClient(path=persist_path)
        self._collection = self._chroma.get_or_create_collection(
            name=coll_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"VectorStore prêt — collection='{coll_name}' "
            f"chemin='{persist_path}' chunks={self._collection.count()}"
        )

        # Cache LRU lié à l'instance (texte de requête → tuple d'embedding)
        self._cached_embed = functools.lru_cache(maxsize=_EMBED_CACHE_SIZE)(
            self._call_embed_api
        )

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _call_embed_api(self, text: str) -> tuple[float, ...]:
        """Embedding d'un texte unique via l'API OpenAI (mis en cache)."""
        resp = self._openai.embeddings.create(model=self._embed_model, input=[text])
        return tuple(resp.data[0].embedding)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embedding par lot avec retry exponentiel (utilisé lors de l'indexation)."""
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
                    logger.warning(
                        f"Erreur API embedding (tentative {attempt}/{self._retries}), "
                        f"nouvel essai dans {wait}s : {exc}"
                    )
                    time.sleep(wait)
        raise RuntimeError(f"Échec embedding après {self._retries} tentatives : {last_error}")

    def embed_query(self, text: str) -> list[float]:
        """Retourne le vecteur d'embedding d'une requête (cache LRU)."""
        return list(self._cached_embed(text))

    def cache_info(self) -> str:
        """Statistiques du cache d'embeddings (hits, misses, taille)."""
        info = self._cached_embed.cache_info()
        return f"hits={info.hits} misses={info.misses} size={info.currsize}/{info.maxsize}"

    # ── Écriture ──────────────────────────────────────────────────────────────

    def count_by_source(self, filename: str) -> int:
        """Nombre de chunks déjà indexés pour un fichier source donné."""
        try:
            result = self._collection.get(where={"source": filename}, include=[])
            return len(result["ids"])
        except Exception:
            return 0

    def write(self, chunks: list, doc_meta) -> int:
        """Encode et upsert les chunks dans ChromaDB. Retourne le nombre de chunks écrits."""
        if not chunks:
            return 0

        existing = self.count_by_source(doc_meta.filename)
        if existing > 0:
            logger.warning(
                f"  '{doc_meta.filename}' a déjà {existing} chunks — upsert (écrasement)."
            )

        ids, texts, metadatas = [], [], []
        for chunk in chunks:
            uid = f"{doc_meta.filename}__p{chunk.page_num}__c{chunk.chunk_index}"
            ids.append(uid)
            texts.append(chunk.text)
            metadatas.append({
                "source": doc_meta.filename,
                "category": doc_meta.category,
                "page": chunk.page_num,
                "section": chunk.section,
                "chunk_index": chunk.chunk_index,
                "enriched": chunk.metadata.get("enriched", False),
                "enriched_reason": chunk.metadata.get("enriched_reason", ""),
                "ocr_ratio": chunk.metadata.get("ocr_ratio", 0.0),
                "ocr_confidence": chunk.metadata.get("ocr_confidence", 1.0),
                "version": doc_meta.version,
                "indexed_date": doc_meta.date,
                # Champs pour le mode de recherche hiérarchique
                "section_path": chunk.metadata.get("section_path", ""),
                "section_chunk_index": chunk.metadata.get("section_chunk_index", 0),
            })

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
            logger.info(f"  Lot {i // self._batch_size + 1} : {len(b_ids)} chunks upsertés")

        logger.info(f"  '{doc_meta.filename}' → {total} chunks dans ChromaDB")
        return total

    # ── Lecture ───────────────────────────────────────────────────────────────

    def vector_search(
        self,
        query: str,
        n_results: int = 20,
        source_filter: list[str] | None = None,
    ) -> list[dict]:
        """Recherche par similarité cosinus. Retourne les chunks avec leur score vectoriel."""
        total = self._collection.count()
        if total == 0:
            return []

        embedding = self.embed_query(query)
        safe_n = min(n_results, total)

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
            logger.error(f"Erreur vector_search : {e}")
            return []

        chunks = []
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            distance = results["distances"][0][i]
            chunks.append({
                "id": results["ids"][0][i],
                "text": doc,
                "metadata": meta,
                # Distance cosinus ∈ [0,2] → similarité ∈ [-1,1]
                "vector_score": 1.0 - distance,
            })
        return chunks

    def get_all_documents(self) -> list[dict]:
        """Retourne tous les chunks de la collection (utilisé pour construire l'index BM25)."""
        result = self._collection.get(include=["documents", "metadatas"])
        chunks = [
            {"id": result["ids"][i], "text": doc, "metadata": result["metadatas"][i]}
            for i, doc in enumerate(result["documents"])
        ]
        logger.info(f"Chargement de {len(chunks)} documents pour l'index BM25")
        return chunks

    def get_chunks_by_indices(
        self,
        source: str,
        chunk_indices: list[int],
    ) -> list[dict]:
        """Récupère des chunks spécifiques par (source, chunk_index) — utilisé par le boost structurel."""
        if not chunk_indices:
            return []
        try:
            result = self._collection.get(
                where={"$and": [
                    {"source": {"$eq": source}},
                    {"chunk_index": {"$in": chunk_indices}},
                ]},
                include=["documents", "metadatas"],
            )
        except Exception as e:
            logger.warning(f"Erreur get_chunks_by_indices : {e}")
            return []
        return [
            {"id": result["ids"][i], "text": doc, "metadata": result["metadatas"][i],
             "hybrid_score": 0.0, "vector_score": 0.0}
            for i, doc in enumerate(result["documents"])
        ]

    def get_chunks_by_section(
        self,
        source: str,
        section_path: str,
        limit: int = 50,
    ) -> list[dict]:
        """Récupère tous les chunks d'une section — utilisé par le boost structurel de section."""
        try:
            result = self._collection.get(
                where={"$and": [
                    {"source": {"$eq": source}},
                    {"section_path": {"$eq": section_path}},
                ]},
                include=["documents", "metadatas"],
            )
        except Exception as e:
            logger.warning(f"Erreur get_chunks_by_section : {e}")
            return []
        chunks = [
            {"id": result["ids"][i], "text": doc, "metadata": result["metadatas"][i],
             "hybrid_score": 0.0, "vector_score": 0.0}
            for i, doc in enumerate(result["documents"])
        ]
        # Tri par index de chunk pour conserver l'ordre de lecture
        chunks.sort(key=lambda c: c["metadata"].get("chunk_index", 0))
        return chunks[:limit]

    def collection_count(self) -> int:
        """Nombre total de chunks dans la collection."""
        return self._collection.count()

    def list_sources(self) -> list[str]:
        """Retourne la liste triée des fichiers source indexés dans la collection."""
        result = self._collection.get(include=["metadatas"])
        sources = {meta.get("source", "") for meta in result["metadatas"]}
        sources.discard("")
        return sorted(sources)
