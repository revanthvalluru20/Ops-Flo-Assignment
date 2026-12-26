"""Pydantic v2 data models for ingestion, chunking, retrieval, and RAG outputs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class QuestionInput(BaseModel):
    """Validates a natural-language maintenance question from the user."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(..., min_length=3, max_length=2000)

    @field_validator("question")
    @classmethod
    def check_meaningful_text(cls, value: str) -> str:
        """Ensure question contains alphanumeric content."""
        if not any(ch.isalnum() for ch in value):
            raise ValueError("Question must contain letters or numbers.")
        return value


class DocumentSegment(BaseModel):
    """Extracted text segment representing one PDF page or one TXT file."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1)
    file_type: Literal["pdf", "txt"]
    page_number: int | None = Field(default=None, ge=1)
    text: str = Field(..., min_length=1)
    content_hash: str = Field(..., min_length=1)


class DocumentFailure(BaseModel):
    """Details for a document that could not be ingested."""

    model_config = ConfigDict(extra="forbid")

    source_filename: str
    file_type: str
    reason: str
    requires_ocr: bool = False


class ProcessedDocumentInfo(BaseModel):
    """Summary of a successfully ingested or skipped document."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    source_filename: str
    file_type: Literal["pdf", "txt"]
    pages_extracted: int = Field(..., ge=0)
    chunks_created: int = Field(default=0, ge=0)
    content_hash: str
    status: Literal["ingested", "updated", "skipped_unchanged", "skipped_duplicate"]


class IngestionReport(BaseModel):
    """Structured report summarizing a document ingestion run."""

    model_config = ConfigDict(extra="forbid")

    documents_dir: str
    processed_documents: list[ProcessedDocumentInfo] = Field(default_factory=list)
    failed_documents: list[DocumentFailure] = Field(default_factory=list)
    segments: list[DocumentSegment] = Field(default_factory=list)
    total_chunks_stored: int = Field(default=0, ge=0)


class DocumentChunk(BaseModel):
    """A single chunk ready for embedding and vector database storage."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    source_filename: str = Field(..., min_length=1)
    file_type: Literal["pdf", "txt"]
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(..., ge=0)
    token_count: int = Field(..., ge=1)
    content_hash: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class RetrievedChunk(BaseModel):
    """Chunk returned by ChromaDB similarity search with distance metrics."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document_id: str
    source_filename: str
    file_type: Literal["pdf", "txt"]
    page_number: int | None = None
    chunk_index: int = 0
    text: str
    distance: float
    similarity: float


class RetrievalOutcome(BaseModel):
    """Result of querying ChromaDB and applying relevance threshold filtering."""

    model_config = ConfigDict(extra="forbid")

    question: str
    top_k: int
    distance_metric: str = "cosine"
    max_cosine_distance: float
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    filtered_out_count: int = 0
    closest_rejected_distance: float | None = None


class SourceCitation(BaseModel):
    """Structured source attribution for an answer."""

    model_config = ConfigDict(extra="forbid")

    source_filename: str
    page_number: int | None = None
    chunk_id: str
    distance: float
    similarity: float

    def format_label(self) -> str:
        """Render a readable filename + page label."""
        page_str = f"Page {self.page_number}" if self.page_number is not None else "N/A (text file)"
        return f"{self.source_filename} ({page_str})"


class LLMResponse(BaseModel):
    """Validated response payload returned by the Groq LLM client."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(..., min_length=1)
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class RAGResult(BaseModel):
    """End-to-end output returned by the RAG orchestration pipeline."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str = Field(default_factory=utc_now_iso)
    question: str
    status: Literal["answered", "insufficient_context", "llm_error"]
    answer: str
    model: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[SourceCitation] = Field(default_factory=list)
    filtered_out_count: int = 0
    closest_rejected_distance: float | None = None
    error_message: str | None = None


class QueryLogEntry(BaseModel):
    """Structured query log record persisted under logs/ (no secrets)."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str
    question: str
    retrieved_chunk_ids: list[str]
    source_documents: list[str]
    page_numbers: list[int | None]
    retrieval_distances: list[float]
    retrieval_similarities: list[float]
    model_name: str
    llm_status: Literal["answered", "skipped_insufficient_context", "error"]
    answer: str
    error_details: str | None = None
