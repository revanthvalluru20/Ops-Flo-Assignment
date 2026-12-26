"""Document ingestion module supporting PDF (via PyMuPDF) and TXT files."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf

from models import (
    DocumentFailure,
    DocumentSegment,
    IngestionReport,
    ProcessedDocumentInfo,
)

SUPPORTED_EXTENSIONS = frozenset({".pdf", ".txt"})


def compute_document_id(source_filename: str) -> str:
    """Create a stable document ID from the normalized filename.

    Using filename identity enables replacing stale chunks when a document is
    updated in place, while `content_hash` detects unchanged or duplicate files.
    """
    normalized = source_filename.strip().lower()
    slug = re.sub(r"[^a-z0-9]+", "_", Path(normalized).stem).strip("_") or "doc"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
    return f"{slug[:32]}_{digest}"


def compute_file_hash(file_path: Path) -> str:
    """Return SHA-256 hex digest of raw file bytes."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _clean_extracted_text(text: str) -> str:
    """Normalize line endings and strip null characters without dropping structure."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _ingest_pdf(
    file_path: Path,
    document_id: str,
    content_hash: str,
) -> tuple[list[DocumentSegment], DocumentFailure | None]:
    """Extract page-level text from a PDF file using PyMuPDF."""
    if file_path.stat().st_size == 0:
        return [], DocumentFailure(
            source_filename=file_path.name,
            file_type="pdf",
            reason="Empty PDF file (0 bytes).",
        )

    try:
        with pymupdf.open(str(file_path)) as doc:
            if doc.is_encrypted:
                return [], DocumentFailure(
                    source_filename=file_path.name,
                    file_type="pdf",
                    reason="Encrypted PDF file; decryption password is required.",
                )
            if doc.page_count == 0:
                return [], DocumentFailure(
                    source_filename=file_path.name,
                    file_type="pdf",
                    reason="PDF contains zero pages.",
                )

            segments: list[DocumentSegment] = []
            for page_index in range(doc.page_count):
                raw_text = doc.load_page(page_index).get_text("text")
                cleaned = _clean_extracted_text(raw_text)
                if cleaned:
                    segments.append(
                        DocumentSegment(
                            document_id=document_id,
                            source_filename=file_path.name,
                            file_type="pdf",
                            page_number=page_index + 1,
                            text=cleaned,
                            content_hash=content_hash,
                        )
                    )
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, RuntimeError, ValueError, OSError) as exc:
        return [], DocumentFailure(
            source_filename=file_path.name,
            file_type="pdf",
            reason=f"Corrupted or unreadable PDF: {exc}",
        )

    if not segments:
        return [], DocumentFailure(
            source_filename=file_path.name,
            file_type="pdf",
            reason=(
                "No extractable text found (likely a scanned or image-only PDF). "
                "OCR preprocessing (e.g., Tesseract or cloud OCR) is required before ingestion."
            ),
            requires_ocr=True,
        )

    return segments, None


def _ingest_txt(
    file_path: Path,
    document_id: str,
    content_hash: str,
) -> tuple[list[DocumentSegment], DocumentFailure | None]:
    """Read and validate a UTF-8 plain-text maintenance document."""
    try:
        raw_text = file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        return [], DocumentFailure(
            source_filename=file_path.name,
            file_type="txt",
            reason=f"Unable to decode text file as UTF-8: {exc}",
        )
    except OSError as exc:
        return [], DocumentFailure(
            source_filename=file_path.name,
            file_type="txt",
            reason=f"Unable to read text file: {exc}",
        )

    cleaned = _clean_extracted_text(raw_text)
    if not cleaned:
        return [], DocumentFailure(
            source_filename=file_path.name,
            file_type="txt",
            reason="Empty text file (no readable content).",
        )

    segment = DocumentSegment(
        document_id=document_id,
        source_filename=file_path.name,
        file_type="txt",
        page_number=None,
        text=cleaned,
        content_hash=content_hash,
    )
    return [segment], None


def ingest_directory(documents_dir: Path | str) -> IngestionReport:
    """Discover and ingest all supported PDF/TXT files in `documents_dir`."""
    resolved_dir = Path(documents_dir)
    report = IngestionReport(documents_dir=str(resolved_dir))

    if not resolved_dir.exists() or not resolved_dir.is_dir():
        report.failed_documents.append(
            DocumentFailure(
                source_filename=str(resolved_dir),
                file_type="directory",
                reason="Documents directory does not exist or is not a directory.",
            )
        )
        return report

    seen_hashes: dict[str, str] = {}
    entries = sorted(
        (path for path in resolved_dir.iterdir() if path.is_file()),
        key=lambda path: path.name.lower(),
    )

    for file_path in entries:
        # Ignore hidden marker files such as .gitkeep
        if file_path.name.startswith("."):
            continue

        suffix = file_path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            report.failed_documents.append(
                DocumentFailure(
                    source_filename=file_path.name,
                    file_type=suffix.lstrip(".") or "unknown",
                    reason=(
                        f"Unsupported file extension '{suffix or '(none)'}'. "
                        "Supported formats: .pdf, .txt."
                    ),
                )
            )
            continue

        try:
            content_hash = compute_file_hash(file_path)
        except OSError as exc:
            report.failed_documents.append(
                DocumentFailure(
                    source_filename=file_path.name,
                    file_type=suffix.lstrip("."),
                    reason=f"Unable to read file for hashing: {exc}",
                )
            )
            continue

        document_id = compute_document_id(file_path.name)
        if content_hash in seen_hashes:
            original_name = seen_hashes[content_hash]
            report.processed_documents.append(
                ProcessedDocumentInfo(
                    document_id=document_id,
                    source_filename=file_path.name,
                    file_type="pdf" if suffix == ".pdf" else "txt",
                    pages_extracted=0,
                    chunks_created=0,
                    content_hash=content_hash,
                    status="skipped_duplicate",
                )
            )
            report.failed_documents.append(
                DocumentFailure(
                    source_filename=file_path.name,
                    file_type=suffix.lstrip("."),
                    reason=f"Duplicate content identical to '{original_name}'; skipped.",
                )
            )
            continue

        if suffix == ".pdf":
            segments, failure = _ingest_pdf(file_path, document_id, content_hash)
        else:
            segments, failure = _ingest_txt(file_path, document_id, content_hash)

        if failure is not None:
            report.failed_documents.append(failure)
            continue

        seen_hashes[content_hash] = file_path.name
        report.segments.extend(segments)
        report.processed_documents.append(
            ProcessedDocumentInfo(
                document_id=document_id,
                source_filename=file_path.name,
                file_type="pdf" if suffix == ".pdf" else "txt",
                pages_extracted=len(segments),
                chunks_created=0,
                content_hash=content_hash,
                status="ingested",
            )
        )

    return report


def format_ingestion_report(report: IngestionReport) -> str:
    """Format an `IngestionReport` into readable terminal output."""
    lines = [
        f"\n=== Document Ingestion Report ({report.documents_dir}) ===",
        f"Processed documents: {len(report.processed_documents)}",
        f"Failed / skipped entries: {len(report.failed_documents)}",
        f"Total chunks stored/updated: {report.total_chunks_stored}",
    ]

    if report.processed_documents:
        lines.append("\nDocuments:")
        for info in report.processed_documents:
            lines.append(
                f"  - [{info.status}] {info.source_filename} "
                f"(id={info.document_id}, pages={info.pages_extracted}, chunks={info.chunks_created})"
            )

    if report.failed_documents:
        lines.append("\nIssues / Failures:")
        for fail in report.failed_documents:
            ocr_note = " [OCR REQUIRED]" if fail.requires_ocr else ""
            lines.append(
                f"  - {fail.source_filename} ({fail.file_type}){ocr_note}: {fail.reason}"
            )

    return "\n".join(lines)
