"""End-to-end Retrieval-Augmented Generation orchestration and query logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from chunking import chunk_segments
from config import Settings
from embeddings import EmbeddingError, LocalEmbeddingGenerator
from ingestion import ingest_directory
from llm_client import GroqLLMClient, LLMClientError
from models import (
    DocumentChunk,
    IngestionReport,
    QueryLogEntry,
    RAGResult,
    RetrievedChunk,
    SourceCitation,
    utc_now_iso,
)
from prompts import build_messages
from retriever import DocumentRetriever
from vector_store import ChromaVectorStore, VectorStoreError

INSUFFICIENT_CONTEXT_MESSAGE = (
    "The available maintenance documents do not contain sufficient relevant "
    "information to answer this question."
)


class MaintenanceRAGPipeline:
    """Coordinates ingestion, embedding, ChromaDB storage, retrieval, Groq LLM, and logging."""

    def __init__(
        self,
        settings: Settings,
        *,
        embedding_generator: LocalEmbeddingGenerator | None = None,
        vector_store: ChromaVectorStore | None = None,
        retriever: DocumentRetriever | None = None,
        llm_client_factory: Callable[[], GroqLLMClient] | None = None,
    ) -> None:
        self.settings = settings
        self.embedding_generator = (
            embedding_generator
            if embedding_generator is not None
            else LocalEmbeddingGenerator(model_name=settings.embedding_model)
        )
        self.vector_store = (
            vector_store
            if vector_store is not None
            else ChromaVectorStore(
                persist_dir=settings.vector_db_dir,
                collection_name=settings.chroma_collection_name,
            )
        )
        self.retriever = (
            retriever
            if retriever is not None
            else DocumentRetriever(
                embedding_generator=self.embedding_generator,
                vector_store=self.vector_store,
                top_k=settings.top_k,
                max_cosine_distance=settings.max_cosine_distance,
            )
        )
        self._llm_client_factory = llm_client_factory or self._default_llm_client_factory

    def _default_llm_client_factory(self) -> GroqLLMClient:
        return GroqLLMClient(
            api_key=self.settings.groq_api_key,
            model=self.settings.groq_model,
            base_url=self.settings.groq_base_url,
            timeout_seconds=self.settings.groq_timeout_seconds,
            max_tokens=self.settings.groq_max_tokens,
        )

    def ingest_documents(
        self,
        documents_dir: Path | str | None = None,
        *,
        force_reingest: bool = False,
    ) -> IngestionReport:
        """Ingest, chunk, embed locally, and persist documents into ChromaDB."""
        target_dir = Path(documents_dir) if documents_dir is not None else self.settings.documents_dir
        report = ingest_directory(target_dir)

        segments_by_doc: dict[str, list] = {}
        for segment in report.segments:
            segments_by_doc.setdefault(segment.document_id, []).append(segment)

        total_stored = 0
        for doc_info in report.processed_documents:
            if doc_info.status == "skipped_duplicate":
                continue

            doc_segments = segments_by_doc.get(doc_info.document_id, [])
            if not doc_segments:
                continue

            if not force_reingest and self.vector_store.has_document_with_hash(
                doc_info.document_id, doc_info.content_hash
            ):
                doc_info.status = "skipped_unchanged"
                doc_info.chunks_created = 0
                continue

            chunks: list[DocumentChunk] = chunk_segments(
                doc_segments,
                chunk_size_tokens=self.settings.chunk_size_tokens,
                chunk_overlap_tokens=self.settings.chunk_overlap_tokens,
            )
            if not chunks:
                continue

            embeddings = self.embedding_generator.embed_texts([c.text for c in chunks])
            already_existed = self.vector_store.has_document(doc_info.document_id)
            stored_count = self.vector_store.replace_document_chunks(
                doc_info.document_id, chunks, embeddings
            )
            doc_info.chunks_created = stored_count
            doc_info.status = "updated" if already_existed else "ingested"
            total_stored += stored_count

        report.total_chunks_stored = total_stored
        return report

    def _build_citations(self, chunks: list[RetrievedChunk]) -> list[SourceCitation]:
        return [
            SourceCitation(
                source_filename=chunk.source_filename,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                distance=chunk.distance,
                similarity=chunk.similarity,
            )
            for chunk in chunks
        ]

    def _write_query_log(self, result: RAGResult) -> None:
        """Append a structured JSONL query log entry and export latest result JSON."""
        llm_status_map = {
            "answered": "answered",
            "insufficient_context": "skipped_insufficient_context",
            "llm_error": "error",
        }
        entry = QueryLogEntry(
            timestamp=result.timestamp,
            question=result.question,
            retrieved_chunk_ids=[c.chunk_id for c in result.retrieved_chunks],
            source_documents=[c.source_filename for c in result.retrieved_chunks],
            page_numbers=[c.page_number for c in result.retrieved_chunks],
            retrieval_distances=[c.distance for c in result.retrieved_chunks],
            retrieval_similarities=[c.similarity for c in result.retrieved_chunks],
            model_name=result.model,
            llm_status=llm_status_map[result.status],  # type: ignore[arg-type]
            answer=result.answer,
            error_details=result.error_message,
        )

        self.settings.logs_dir.mkdir(parents=True, exist_ok=True)
        with self.settings.query_logs_path.open("a", encoding="utf-8") as handle:
            handle.write(entry.model_dump_json() + "\n")

        self.settings.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.settings.latest_output_path.write_text(
            json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def get_recent_logs(self, limit: int = 10) -> list[QueryLogEntry]:
        """Load up to `limit` most recent query log entries from `logs/query_logs.jsonl`."""
        log_path = self.settings.query_logs_path
        if not log_path.exists():
            return []
        entries: list[QueryLogEntry] = []
        for line in log_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                entries.append(QueryLogEntry.model_validate_json(stripped))
            except Exception:
                continue
        return entries[-limit:][::-1]

    def answer_question(
        self,
        question: str,
        *,
        top_k: int | None = None,
        max_cosine_distance: float | None = None,
    ) -> RAGResult:
        """Execute the full RAG flow: validate -> embed -> retrieve -> prompt -> Groq -> log."""
        retrieval = self.retriever.retrieve(
            question,
            top_k=top_k,
            max_cosine_distance=max_cosine_distance,
        )

        if not retrieval.chunks:
            result = RAGResult(
                timestamp=utc_now_iso(),
                question=retrieval.question,
                status="insufficient_context",
                answer=INSUFFICIENT_CONTEXT_MESSAGE,
                model=self.settings.groq_model,
                retrieved_chunks=[],
                citations=[],
                filtered_out_count=retrieval.filtered_out_count,
                closest_rejected_distance=retrieval.closest_rejected_distance,
            )
            self._write_query_log(result)
            return result

        citations = self._build_citations(retrieval.chunks)
        messages = build_messages(retrieval.question, retrieval.chunks)

        try:
            llm_client = self._llm_client_factory()
            llm_response = llm_client.generate(messages)
        except LLMClientError as exc:
            result = RAGResult(
                timestamp=utc_now_iso(),
                question=retrieval.question,
                status="llm_error",
                answer=f"LLM request failed (no fabricated answer returned): {exc}",
                model=self.settings.groq_model,
                retrieved_chunks=retrieval.chunks,
                citations=citations,
                filtered_out_count=retrieval.filtered_out_count,
                closest_rejected_distance=retrieval.closest_rejected_distance,
                error_message=str(exc),
            )
            self._write_query_log(result)
            return result

        result = RAGResult(
            timestamp=utc_now_iso(),
            question=retrieval.question,
            status="answered",
            answer=llm_response.content,
            model=llm_response.model,
            retrieved_chunks=retrieval.chunks,
            citations=citations,
            filtered_out_count=retrieval.filtered_out_count,
            closest_rejected_distance=retrieval.closest_rejected_distance,
        )
        self._write_query_log(result)
        return result


__all__ = [
    "INSUFFICIENT_CONTEXT_MESSAGE",
    "MaintenanceRAGPipeline",
    "EmbeddingError",
    "VectorStoreError",
]
