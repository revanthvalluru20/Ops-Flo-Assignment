"""Sentence-aware token-approximated text chunking with deterministic chunk IDs."""

from __future__ import annotations

import hashlib
import re

from models import DocumentChunk, DocumentSegment

# Splits on sentence-ending punctuation followed by whitespace and a sentence start.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'\-\[])")

# Common abbreviations that should not trigger a sentence split.
_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "ms.",
        "mrs.",
        "dr.",
        "vs.",
        "no.",
        "fig.",
        "eq.",
        "sec.",
        "ref.",
        "e.g.",
        "i.e.",
        "approx.",
        "etc.",
    }
)


def _split_unit_into_sentences(unit: str) -> list[str]:
    """Split a paragraph or block into sentences without splitting abbreviations."""
    raw_parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(unit) if part.strip()]
    if not raw_parts:
        return []
    merged: list[str] = [raw_parts[0]]
    for part in raw_parts[1:]:
        prev_words = merged[-1].split()
        last_word = prev_words[-1].lower() if prev_words else ""
        if last_word in _ABBREVIATIONS:
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def estimate_tokens(text: str) -> int:
    """Estimate token count offline using a conservative word-to-token factor.

    Uses `round(words * 1.3)` (minimum 1 for non-empty text), which approximates
    subword tokenization (e.g., BPE/WordPiece) without requiring network access.
    """
    words = text.split()
    if not words:
        return 0
    return max(1, round(len(words) * 1.3))


def split_into_sentences(text: str) -> list[str]:
    """Split text into paragraphs and sentences without breaking mid-sentence."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    sentences: list[str] = []
    for paragraph in paragraphs:
        # Preserve single-line bullets/headers cleanly while joining wrapped prose.
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        units: list[str] = []
        buffer: list[str] = []
        for line in lines:
            is_structured_line = bool(
                re.match(r"^(?:[-*•]|\d+[.)]|#{1,6}\s|[A-Z][A-Za-z0-9 &/-]{2,40}:)", line)
            )
            if is_structured_line:
                if buffer:
                    units.append(" ".join(buffer))
                    buffer = []
                units.append(line)
            else:
                buffer.append(line)
        if buffer:
            units.append(" ".join(buffer))

        for unit in units:
            sentences.extend(_split_unit_into_sentences(unit))
    return sentences


def _split_oversized_sentence(sentence: str, max_tokens: int) -> list[str]:
    """Fall back to word-boundary slicing when one sentence exceeds chunk size."""
    words = sentence.split()
    if not words:
        return []
    max_words = max(1, int(max_tokens / 1.3))
    slices: list[str] = []
    for start in range(0, len(words), max_words):
        part = " ".join(words[start : start + max_words]).strip()
        if part:
            slices.append(part)
    return slices


def _build_chunk_id(
    document_id: str,
    page_number: int | None,
    chunk_index: int,
    text: str,
) -> str:
    """Create a stable, deterministic chunk identifier."""
    page_tag = f"p{page_number}" if page_number is not None else "ptxt"
    normalized = re.sub(r"\s+", " ", text.strip())
    text_digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    return f"{document_id}_{page_tag}_c{chunk_index:04d}_{text_digest}"


def chunk_segment(
    segment: DocumentSegment,
    *,
    chunk_size_tokens: int = 500,
    chunk_overlap_tokens: int = 100,
) -> list[DocumentChunk]:
    """Chunk one extracted document segment into overlapping sentence-aligned chunks."""
    if chunk_size_tokens <= 0:
        raise ValueError("chunk_size_tokens must be a positive integer.")
    if chunk_overlap_tokens < 0:
        raise ValueError("chunk_overlap_tokens cannot be negative.")
    if chunk_overlap_tokens >= chunk_size_tokens:
        raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens.")

    raw_sentences = split_into_sentences(segment.text)
    if not raw_sentences:
        return []

    sentences: list[str] = []
    for sentence in raw_sentences:
        if estimate_tokens(sentence) > chunk_size_tokens:
            sentences.extend(_split_oversized_sentence(sentence, chunk_size_tokens))
        else:
            sentences.append(sentence)

    chunks: list[DocumentChunk] = []
    current_sentences: list[str] = []
    current_tokens = 0
    seen_chunk_ids: set[str] = set()

    def _emit_chunk(items: list[str]) -> None:
        chunk_text = " ".join(items).strip()
        if not chunk_text:
            return
        chunk_index = len(chunks)
        chunk_id = _build_chunk_id(
            segment.document_id, segment.page_number, chunk_index, chunk_text
        )
        if chunk_id in seen_chunk_ids:
            return
        seen_chunk_ids.add(chunk_id)
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=segment.document_id,
                source_filename=segment.source_filename,
                file_type=segment.file_type,
                page_number=segment.page_number,
                chunk_index=chunk_index,
                token_count=estimate_tokens(chunk_text),
                content_hash=segment.content_hash,
                text=chunk_text,
            )
        )

    for sentence in sentences:
        sent_tokens = estimate_tokens(sentence)
        if current_sentences and current_tokens + sent_tokens > chunk_size_tokens:
            _emit_chunk(current_sentences)
            # Build trailing sentence overlap up to chunk_overlap_tokens.
            overlap_sentences: list[str] = []
            overlap_tokens = 0
            if chunk_overlap_tokens > 0:
                for prev in reversed(current_sentences):
                    prev_tokens = estimate_tokens(prev)
                    if overlap_sentences and overlap_tokens + prev_tokens > chunk_overlap_tokens:
                        break
                    if prev_tokens > chunk_overlap_tokens and overlap_sentences:
                        break
                    if prev_tokens <= chunk_overlap_tokens:
                        overlap_sentences.insert(0, prev)
                        overlap_tokens += prev_tokens
                    else:
                        # Include part of a long trailing sentence only if nothing else fits.
                        break
            current_sentences = overlap_sentences
            current_tokens = overlap_tokens

        current_sentences.append(sentence)
        current_tokens += sent_tokens

    if current_sentences:
        _emit_chunk(current_sentences)

    return chunks


def chunk_segments(
    segments: list[DocumentSegment],
    *,
    chunk_size_tokens: int = 500,
    chunk_overlap_tokens: int = 100,
) -> list[DocumentChunk]:
    """Chunk a collection of document segments while preventing duplicate IDs."""
    all_chunks: list[DocumentChunk] = []
    seen_ids: set[str] = set()
    for segment in segments:
        segment_chunks = chunk_segment(
            segment,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
        for chunk in segment_chunks:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                all_chunks.append(chunk)
    return all_chunks
