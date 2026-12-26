"""Tests for persistent ChromaDB storage using isolated temporary directories."""

from __future__ import annotations

from pathlib import Path

from models import DocumentChunk
from vector_store import ChromaVectorStore


def _chunk(
    chunk_id: str,
    doc_id: str,
    filename: str,
    page: int | None,
    text: str,
    content_hash: str = "hash1",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        source_filename=filename,
        file_type="pdf" if page is not None else "txt",
        page_number=page,
        chunk_index=0,
        token_count=10,
        content_hash=content_hash,
        text=text,
    )


def test_chromadb_insertion_persistence_and_query(tmp_path: Path) -> None:
    persist_dir = tmp_path / "chroma_test"
    store = ChromaVectorStore(persist_dir=persist_dir, collection_name="test_maintenance")

    c1 = _chunk("c1", "doc_motor", "motor.pdf", 1, "Motor cooling fins blocked.")
    c2 = _chunk("c2", "doc_belt", "conveyor.pdf", 2, "Conveyor belt tracking drift.")
    c3 = _chunk("c3", "doc_pm", "preventive.txt", None, "Inspection log documentation.")

    inserted = store.upsert_chunks(
        [c1, c2, c3],
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )
    assert inserted == 3
    assert store.count() == 3

    # Re-open fresh client against same directory to prove persistence.
    reopened = ChromaVectorStore(persist_dir=persist_dir, collection_name="test_maintenance")
    assert reopened.count() == 3
    assert reopened.has_document_with_hash("doc_motor", "hash1") is True
    assert reopened.has_document_with_hash("doc_motor", "different_hash") is False

    results = reopened.query([0.98, 0.05, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0].chunk_id == "c1"
    assert results[0].source_filename == "motor.pdf"
    assert results[0].page_number == 1
    assert results[0].distance < results[1].distance

    # Text file page_number sentinel decodes cleanly back to None.
    pm_results = reopened.query([0.0, 0.0, 1.0], top_k=1)
    assert pm_results[0].page_number is None


def test_chromadb_replace_and_delete_document_chunks(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma_replace", collection_name="test_rep")
    old_chunk = _chunk("old_1", "doc_a", "a.pdf", 1, "Old text", content_hash="h1")
    store.upsert_chunks([old_chunk], [[1.0, 0.0]])
    assert store.count() == 1

    new_chunk = _chunk("new_1", "doc_a", "a.pdf", 1, "Updated text", content_hash="h2")
    store.replace_document_chunks("doc_a", [new_chunk], [[0.0, 1.0]])
    assert store.count() == 1
    assert store.has_document_with_hash("doc_a", "h1") is False
    assert store.has_document_with_hash("doc_a", "h2") is True

    removed = store.delete_document("doc_a")
    assert removed == 1
    assert store.count() == 0
    assert store.query([1.0, 0.0], top_k=3) == []
