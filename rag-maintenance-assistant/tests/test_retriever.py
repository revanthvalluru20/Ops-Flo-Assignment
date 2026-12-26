"""Tests for retrieval filtering and threshold handling."""

from __future__ import annotations

from pathlib import Path

from embeddings import LocalEmbeddingGenerator
from models import DocumentChunk
from retriever import DocumentRetriever
from vector_store import ChromaVectorStore


class _KeywordVectorModel:
    """Deterministic 3D embedding stub for fast isolated retriever tests."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        vectors = []
        for text in texts:
            low = text.lower()
            if "motor" in low:
                vectors.append([1.0, 0.0, 0.0])
            elif "belt" in low or "conveyor" in low:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


def test_retriever_returns_relevant_chunks_with_metadata(tmp_path: Path) -> None:
    embedder = LocalEmbeddingGenerator(_model_instance=_KeywordVectorModel())
    store = ChromaVectorStore(persist_dir=tmp_path / "ret_db", collection_name="ret_test")
    chunks = [
        DocumentChunk(
            chunk_id="m1",
            document_id="doc_motor",
            source_filename="motor_maintenance.pdf",
            file_type="pdf",
            page_number=1,
            chunk_index=0,
            token_count=12,
            content_hash="h1",
            text="Motor overheating checks include inspecting cooling airflow.",
        ),
        DocumentChunk(
            chunk_id="b1",
            document_id="doc_belt",
            source_filename="conveyor_maintenance.pdf",
            file_type="pdf",
            page_number=1,
            chunk_index=0,
            token_count=12,
            content_hash="h2",
            text="Conveyor belt misalignment causes edge wear.",
        ),
    ]
    store.upsert_chunks(chunks, embedder.embed_texts([c.text for c in chunks]))

    retriever = DocumentRetriever(embedder, store, top_k=2, max_cosine_distance=0.4)
    outcome = retriever.retrieve("Why is the motor running hot?")
    assert len(outcome.chunks) == 1
    assert outcome.chunks[0].chunk_id == "m1"
    assert outcome.chunks[0].source_filename == "motor_maintenance.pdf"
    assert outcome.chunks[0].page_number == 1
    assert outcome.filtered_out_count == 1
    assert outcome.closest_rejected_distance is not None


def test_retriever_empty_store_and_irrelevant_query(tmp_path: Path) -> None:
    embedder = LocalEmbeddingGenerator(_model_instance=_KeywordVectorModel())
    store = ChromaVectorStore(persist_dir=tmp_path / "empty_ret_db", collection_name="empty_test")
    retriever = DocumentRetriever(embedder, store, top_k=3, max_cosine_distance=0.5)

    empty_outcome = retriever.retrieve("How to inspect motor bearings?")
    assert empty_outcome.chunks == []

    # Add unrelated doc and ensure distance threshold filters it out.
    store.upsert_chunks(
        [
            DocumentChunk(
                chunk_id="b1",
                document_id="doc_belt",
                source_filename="conveyor_maintenance.pdf",
                file_type="pdf",
                page_number=1,
                chunk_index=0,
                token_count=8,
                content_hash="h2",
                text="Conveyor belt tracking notes.",
            )
        ],
        embedder.embed_texts(["Conveyor belt tracking notes."]),
    )
    unrelated = retriever.retrieve("Who won the cricket world cup?")
    assert unrelated.chunks == []
    assert unrelated.filtered_out_count == 1
