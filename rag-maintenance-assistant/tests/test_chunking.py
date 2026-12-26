"""Tests for sentence-aware overlapping text chunking."""

from __future__ import annotations

import pytest

from chunking import chunk_segment, chunk_segments, estimate_tokens
from models import DocumentSegment


def _make_segment(text: str, page_number: int | None = 1) -> DocumentSegment:
    return DocumentSegment(
        document_id="motor_doc_abc123",
        source_filename="motor_maintenance.pdf",
        file_type="pdf" if page_number is not None else "txt",
        page_number=page_number,
        text=text,
        content_hash="deadbeef1234",
    )


def test_chunk_creation_overlap_and_metadata_preservation() -> None:
    sentences = [
        f"Sentence {idx} describes an industrial motor bearing inspection check and thermal trend observation."
        for idx in range(1, 35)
    ]
    segment = _make_segment(" ".join(sentences), page_number=2)

    chunks = chunk_segment(segment, chunk_size_tokens=120, chunk_overlap_tokens=30)
    assert len(chunks) >= 3
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(chunk.document_id == "motor_doc_abc123" for chunk in chunks)
    assert all(chunk.source_filename == "motor_maintenance.pdf" for chunk in chunks)
    assert all(chunk.page_number == 2 for chunk in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    # Verify trailing sentence(s) from chunk 0 overlap into chunk 1.
    first_sentences = {s.strip() for s in chunks[0].text.split(".") if s.strip()}
    second_sentences = {s.strip() for s in chunks[1].text.split(".") if s.strip()}
    assert first_sentences.intersection(second_sentences)


def test_chunk_ids_are_deterministic_and_unique() -> None:
    text = "First maintenance sentence. Second inspection sentence. Third lubrication check."
    segment = _make_segment(text, page_number=1)

    run_one = chunk_segment(segment, chunk_size_tokens=500, chunk_overlap_tokens=100)
    run_two = chunk_segment(segment, chunk_size_tokens=500, chunk_overlap_tokens=100)
    assert [c.chunk_id for c in run_one] == [c.chunk_id for c in run_two]
    assert len({c.chunk_id for c in run_one}) == len(run_one)

    # Chunking the same segment twice in chunk_segments avoids duplicates.
    deduped = chunk_segments([segment, segment], chunk_size_tokens=500, chunk_overlap_tokens=100)
    assert len(deduped) == len(run_one)


def test_short_document_produces_single_chunk() -> None:
    segment = _make_segment("Check belt tension safely during shutdown.", page_number=None)
    chunks = chunk_segment(segment, chunk_size_tokens=500, chunk_overlap_tokens=100)
    assert len(chunks) == 1
    assert chunks[0].text == "Check belt tension safely during shutdown."
    assert chunks[0].page_number is None
    assert chunks[0].token_count == estimate_tokens(chunks[0].text)


def test_invalid_chunk_parameters_raise_value_error() -> None:
    segment = _make_segment("Valid text.")
    with pytest.raises(ValueError):
        chunk_segment(segment, chunk_size_tokens=0, chunk_overlap_tokens=0)
    with pytest.raises(ValueError):
        chunk_segment(segment, chunk_size_tokens=100, chunk_overlap_tokens=-1)
    with pytest.raises(ValueError):
        chunk_segment(segment, chunk_size_tokens=100, chunk_overlap_tokens=100)
