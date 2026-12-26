"""Tests for PDF/TXT document ingestion and error handling."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from ingestion import compute_document_id, ingest_directory


def _create_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((50, 72), text, fontsize=11)
    doc.save(str(path))
    doc.close()


def test_ingest_pdf_and_txt_preserves_metadata(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    _create_pdf(
        docs / "sample_motor.pdf",
        ["Motor overheating inspection steps.", "Motor bearing lubrication notes."],
    )
    (docs / "notes.txt").write_text("Preventive maintenance schedule notes.", encoding="utf-8")

    report = ingest_directory(docs)
    assert len(report.processed_documents) == 2
    assert len(report.failed_documents) == 0
    assert len(report.segments) == 3

    pdf_segments = [s for s in report.segments if s.source_filename == "sample_motor.pdf"]
    assert [s.page_number for s in pdf_segments] == [1, 2]
    assert all(s.file_type == "pdf" for s in pdf_segments)
    assert all(s.document_id == compute_document_id("sample_motor.pdf") for s in pdf_segments)

    txt_segments = [s for s in report.segments if s.source_filename == "notes.txt"]
    assert len(txt_segments) == 1
    assert txt_segments[0].page_number is None
    assert txt_segments[0].file_type == "txt"


def test_ingest_handles_empty_corrupt_scanned_and_unsupported_files(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()

    # Empty PDF (0 bytes)
    (docs / "empty.pdf").write_bytes(b"")
    # Corrupted PDF
    (docs / "corrupt.pdf").write_bytes(b"%PDF-1.4 broken binary garbage")
    # Scanned/blank PDF with a page but zero extractable text
    _create_pdf(docs / "scanned.pdf", [""])
    # Empty text file
    (docs / "empty.txt").write_text("   \n\t  ", encoding="utf-8")
    # Unsupported extension
    (docs / "manual.docx").write_text("unsupported", encoding="utf-8")
    # Valid file to confirm partial success still works
    (docs / "valid.txt").write_text("Valid conveyor maintenance observation.", encoding="utf-8")

    report = ingest_directory(docs)
    assert [d.source_filename for d in report.processed_documents] == ["valid.txt"]
    assert len(report.segments) == 1

    failures = {f.source_filename: f for f in report.failed_documents}
    assert set(failures.keys()) == {
        "empty.pdf",
        "corrupt.pdf",
        "scanned.pdf",
        "empty.txt",
        "manual.docx",
    }
    assert failures["scanned.pdf"].requires_ocr is True
    assert "OCR" in failures["scanned.pdf"].reason


def test_ingest_detects_duplicate_documents_by_content_hash(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    content = "Conveyor belt tracking and misalignment reference text."
    (docs / "a_conveyor.txt").write_text(content, encoding="utf-8")
    (docs / "b_conveyor_copy.txt").write_text(content, encoding="utf-8")

    report = ingest_directory(docs)
    statuses = {d.source_filename: d.status for d in report.processed_documents}
    assert statuses == {
        "a_conveyor.txt": "ingested",
        "b_conveyor_copy.txt": "skipped_duplicate",
    }
    assert len(report.segments) == 1
    assert any(f.source_filename == "b_conveyor_copy.txt" for f in report.failed_documents)


def test_ingest_missing_directory_reports_failure(tmp_path: Path) -> None:
    report = ingest_directory(tmp_path / "does_not_exist")
    assert len(report.processed_documents) == 0
    assert len(report.failed_documents) == 1
