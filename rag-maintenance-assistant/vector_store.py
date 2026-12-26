"""Persistent ChromaDB vector store wrapper for maintenance document chunks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from config import DEFAULT_COLLECTION_NAME, VECTOR_DB_DIR
from models import DocumentChunk, RetrievedChunk

# ChromaDB metadata values must be str, int, float, or bool (never None).
_NO_PAGE_SENTINEL = -1


class VectorStoreError(RuntimeError):
    """Raised when a ChromaDB persistence or query operation fails."""


def _encode_page(page_number: int | None) -> int:
    return page_number if page_number is not None else _NO_PAGE_SENTINEL


def _decode_page(raw_page: Any) -> int | None:
    if raw_page is None:
        return None
    try:
        page_int = int(raw_page)
    except (TypeError, ValueError):
        return None
    return page_int if page_int >= 1 else None


class ChromaVectorStore:
    """Manages persistent storage and cosine similarity search in ChromaDB."""

    distance_metric = "cosine"

    def __init__(
        self,
        persist_dir: Path | str = VECTOR_DB_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        try:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            # get_or_create preserves existing vectors across restarts.
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": self.distance_metric},
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize ChromaDB at '{self.persist_dir}': {exc}"
            ) from exc

    def _build_metadata(self, chunk: DocumentChunk) -> dict[str, Any]:
        return {
            "document_id": chunk.document_id,
            "source_filename": chunk.source_filename,
            "file_type": chunk.file_type,
            "page_number": _encode_page(chunk.page_number),
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
            "content_hash": chunk.content_hash,
        }

    def has_document_with_hash(self, document_id: str, content_hash: str) -> bool:
        """Return True if chunks for `document_id` with exact `content_hash` exist."""
        try:
            result = self._collection.get(
                where={
                    "$and": [
                        {"document_id": {"$eq": document_id}},
                        {"content_hash": {"$eq": content_hash}},
                    ]
                },
                limit=1,
                include=["metadatas"],
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to check existing document hash for '{document_id}': {exc}"
            ) from exc
        return bool(result.get("ids"))

    def has_document(self, document_id: str) -> bool:
        """Return True if any chunk exists for `document_id`."""
        try:
            result = self._collection.get(
                where={"document_id": {"$eq": document_id}},
                limit=1,
                include=[],
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to check document existence for '{document_id}': {exc}"
            ) from exc
        return bool(result.get("ids"))

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Insert or update chunks with precomputed embeddings."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [self._build_metadata(chunk) for chunk in chunks]

        try:
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert chunks into ChromaDB: {exc}") from exc
        return len(chunks)

    def delete_document(self, document_id: str) -> int:
        """Delete all stored chunks belonging to `document_id` and return removed count."""
        try:
            existing = self._collection.get(
                where={"document_id": {"$eq": document_id}},
                include=[],
            )
            existing_ids = list(existing.get("ids") or [])
            if existing_ids:
                self._collection.delete(ids=existing_ids)
            return len(existing_ids)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete chunks for document '{document_id}': {exc}"
            ) from exc

    def replace_document_chunks(
        self,
        document_id: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Replace all previous chunks for a document atomically at the logical level."""
        self.delete_document(document_id)
        return self.upsert_chunks(chunks, embeddings)

    def count(self) -> int:
        """Return total number of stored chunks in the collection."""
        try:
            return int(self._collection.count())
        except Exception as exc:
            raise VectorStoreError(f"Failed to count ChromaDB records: {exc}") from exc

    def query(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 4,
    ) -> list[RetrievedChunk]:
        """Search for the nearest chunks using cosine distance."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        total_count = self.count()
        if total_count == 0:
            return []

        n_results = min(top_k, total_count)
        try:
            raw = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB similarity query failed: {exc}") from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for chunk_id, doc_text, meta, dist in zip(
            ids_list, docs_list, metas_list, dists_list
        ):
            if not doc_text or not str(doc_text).strip():
                continue
            metadata = meta or {}
            distance_val = round(float(dist), 4)
            # Cosine similarity = 1 - cosine distance (clamped to [-1, 1]).
            similarity_val = round(max(-1.0, min(1.0, 1.0 - float(dist))), 4)
            file_type = str(metadata.get("file_type", "txt"))
            if file_type not in ("pdf", "txt"):
                file_type = "txt"
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    document_id=str(metadata.get("document_id", "")),
                    source_filename=str(metadata.get("source_filename", "unknown")),
                    file_type=file_type,  # type: ignore[arg-type]
                    page_number=_decode_page(metadata.get("page_number")),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    text=str(doc_text),
                    distance=distance_val,
                    similarity=similarity_val,
                )
            )
        results.sort(key=lambda item: item.distance)
        return results

    def list_documents(self) -> list[dict[str, Any]]:
        """Summarize unique documents stored in the collection."""
        try:
            raw = self._collection.get(include=["metadatas"])
        except Exception as exc:
            raise VectorStoreError(f"Failed to list ChromaDB documents: {exc}") from exc

        grouped: dict[str, dict[str, Any]] = {}
        for meta in raw.get("metadatas") or []:
            if not meta:
                continue
            doc_id = str(meta.get("document_id", "unknown"))
            entry = grouped.setdefault(
                doc_id,
                {
                    "document_id": doc_id,
                    "source_filename": str(meta.get("source_filename", "unknown")),
                    "file_type": str(meta.get("file_type", "txt")),
                    "chunk_count": 0,
                    "pages": set(),
                    "content_hash": str(meta.get("content_hash", "")),
                },
            )
            entry["chunk_count"] += 1
            decoded_page = _decode_page(meta.get("page_number"))
            if decoded_page is not None:
                entry["pages"].add(decoded_page)

        summaries: list[dict[str, Any]] = []
        for entry in grouped.values():
            pages = sorted(entry["pages"])
            summaries.append(
                {
                    "document_id": entry["document_id"],
                    "source_filename": entry["source_filename"],
                    "file_type": entry["file_type"],
                    "chunk_count": entry["chunk_count"],
                    "pages": pages,
                    "content_hash": entry["content_hash"][:12],
                }
            )
        summaries.sort(key=lambda item: item["source_filename"].lower())
        return summaries

    def get_stats(self) -> dict[str, Any]:
        """Return collection statistics for CLI reporting."""
        documents = self.list_documents()
        return {
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "distance_metric": self.distance_metric,
            "total_documents": len(documents),
            "total_chunks": self.count(),
            "documents": documents,
        }
