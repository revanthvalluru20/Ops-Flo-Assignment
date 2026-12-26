"""Interactive CLI entry point for the Maintenance RAG Assistant (Task 4)."""

from __future__ import annotations

import sys
from typing import Callable

from pydantic import ValidationError

from config import is_placeholder_api_key, load_settings
from embeddings import EmbeddingError
from ingestion import format_ingestion_report
from rag_pipeline import MaintenanceRAGPipeline
from vector_store import VectorStoreError


def _print_menu(output_func: Callable[[str], None]) -> None:
    output_func("\n=== Maintenance RAG Assistant (Task 4) ===")
    output_func("1. Ingest maintenance documents")
    output_func("2. Ask a maintenance question")
    output_func("3. View available documents")
    output_func("4. View vector database statistics")
    output_func("5. View recent query logs")
    output_func("6. Exit")


def _format_page(page_number: int | None) -> str:
    return f"Page {page_number}" if page_number is not None else "N/A (text file)"


def _handle_ingest(
    pipeline: MaintenanceRAGPipeline,
    input_func: Callable[[str], str],
    output_func: Callable[[str], None],
) -> None:
    force_raw = input_func("\nForce re-ingest unchanged documents? (y/N): ").strip().lower()
    force = force_raw in ("y", "yes")
    output_func(
        f"Loading local embedding model '{pipeline.settings.embedding_model}' "
        "(first run may download weights and require local memory)..."
    )
    report = pipeline.ingest_documents(force_reingest=force)
    output_func(format_ingestion_report(report))


def _handle_ask(
    pipeline: MaintenanceRAGPipeline,
    input_func: Callable[[str], str],
    output_func: Callable[[str], None],
) -> None:
    question = input_func("\nEnter maintenance question: ")
    result = pipeline.answer_question(question)

    output_func(f"\nQuestion: {result.question}")
    output_func(f"Status: {result.status}")
    output_func(f"Retrieved chunks (accepted): {len(result.retrieved_chunks)}")
    if result.filtered_out_count:
        output_func(
            f"Filtered out above distance threshold "
            f"({pipeline.settings.max_cosine_distance}): {result.filtered_out_count}"
            + (
                f" (closest rejected distance={result.closest_rejected_distance})"
                if result.closest_rejected_distance is not None
                else ""
            )
        )

    if result.retrieved_chunks:
        output_func("\n--- Retrieved Context Excerpts ---")
        for idx, chunk in enumerate(result.retrieved_chunks, start=1):
            excerpt = chunk.text.replace("\n", " ")
            if len(excerpt) > 260:
                excerpt = excerpt[:257].rstrip() + "..."
            output_func(
                f"[{idx}] {chunk.source_filename} | {_format_page(chunk.page_number)} | "
                f"distance={chunk.distance:.4f} | similarity={chunk.similarity:.4f} | "
                f"chunk_id={chunk.chunk_id}"
            )
            output_func(f"    Excerpt: {excerpt}")

    output_func(f"\n--- Answer ({result.model}) ---")
    output_func(result.answer)

    if result.citations:
        output_func("\n--- Sources Cited / Retrieved ---")
        for idx, citation in enumerate(result.citations, start=1):
            output_func(
                f"  {idx}. {citation.format_label()} "
                f"[distance={citation.distance:.4f}, similarity={citation.similarity:.4f}]"
            )
    output_func(f"\nQuery log updated: {pipeline.settings.query_logs_path}")


def _handle_view_documents(
    pipeline: MaintenanceRAGPipeline,
    output_func: Callable[[str], None],
) -> None:
    docs_dir = pipeline.settings.documents_dir
    output_func(f"\nSource directory: {docs_dir}")
    files = (
        sorted(p for p in docs_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        if docs_dir.exists()
        else []
    )
    if not files:
        output_func("  (No files found in data/documents/)")
    else:
        output_func(f"Files on disk ({len(files)}):")
        for f in files:
            size_kb = f.stat().st_size / 1024.0
            output_func(f"  - {f.name} ({size_kb:.1f} KB)")

    indexed = pipeline.vector_store.list_documents()
    output_func(f"\nIndexed in ChromaDB ({len(indexed)}):")
    if not indexed:
        output_func("  (No documents indexed yet. Run option 1 first.)")
    else:
        for item in indexed:
            pages = ", ".join(str(p) for p in item["pages"]) if item["pages"] else "N/A (text)"
            output_func(
                f"  - {item['source_filename']} | id={item['document_id']} | "
                f"chunks={item['chunk_count']} | pages=[{pages}]"
            )


def _handle_stats(
    pipeline: MaintenanceRAGPipeline,
    output_func: Callable[[str], None],
) -> None:
    stats = pipeline.vector_store.get_stats()
    output_func("\n=== Vector Database Statistics ===")
    output_func(f"Collection: {stats['collection_name']}")
    output_func(f"Storage directory: {stats['persist_dir']}")
    output_func(f"Distance metric: {stats['distance_metric']}")
    output_func(f"Total documents: {stats['total_documents']}")
    output_func(f"Total chunks: {stats['total_chunks']}")
    output_func(f"Embedding model: {pipeline.settings.embedding_model}")
    output_func(
        f"Chunking: ~{pipeline.settings.chunk_size_tokens} tokens, "
        f"overlap ~{pipeline.settings.chunk_overlap_tokens} tokens"
    )
    output_func(
        f"Retrieval: top_k={pipeline.settings.top_k}, "
        f"max_cosine_distance={pipeline.settings.max_cosine_distance}"
    )
    output_func(f"Configured Groq model: {pipeline.settings.groq_model}")
    key_ready = not is_placeholder_api_key(pipeline.settings.groq_api_key)
    output_func(f"GROQ_API_KEY configured: {'Yes' if key_ready else 'No'}")


def _handle_logs(
    pipeline: MaintenanceRAGPipeline,
    output_func: Callable[[str], None],
) -> None:
    entries = pipeline.get_recent_logs(limit=10)
    if not entries:
        output_func("\nNo query logs recorded yet.")
        return
    output_func(f"\nRecent query logs ({len(entries)}):")
    for idx, entry in enumerate(entries, start=1):
        sources = ", ".join(sorted(set(entry.source_documents))) or "none"
        output_func(
            f"  {idx}. [{entry.timestamp}] status={entry.llm_status} | "
            f"model={entry.model_name} | sources=[{sources}]"
        )
        output_func(f"     Q: {entry.question}")
        if entry.error_details:
            output_func(f"     Error: {entry.error_details}")


def run_cli(
    *,
    input_func: Callable[[str], str] = input,
    output_func: Callable[[str], None] = print,
    pipeline: MaintenanceRAGPipeline | None = None,
) -> int:
    """Run the interactive terminal loop until the user exits."""
    try:
        settings = load_settings()
        active_pipeline = pipeline if pipeline is not None else MaintenanceRAGPipeline(settings)
    except (ValueError, VectorStoreError) as exc:
        output_func(f"Startup error: {exc}")
        return 1

    output_func(f"Vector DB: {active_pipeline.settings.vector_db_dir}")
    output_func(f"Embedding model: {active_pipeline.settings.embedding_model}")
    output_func(f"Groq model: {active_pipeline.settings.groq_model}")
    key_ready = not is_placeholder_api_key(active_pipeline.settings.groq_api_key)
    output_func(f"GROQ_API_KEY configured: {'Yes' if key_ready else 'No'}")

    while True:
        _print_menu(output_func)
        try:
            choice = input_func("\nSelect an option (1-6): ").strip()
        except (EOFError, KeyboardInterrupt):
            output_func("\nExiting Maintenance RAG Assistant. Goodbye.")
            return 0

        try:
            if choice == "1":
                _handle_ingest(active_pipeline, input_func, output_func)
            elif choice == "2":
                _handle_ask(active_pipeline, input_func, output_func)
            elif choice == "3":
                _handle_view_documents(active_pipeline, output_func)
            elif choice == "4":
                _handle_stats(active_pipeline, output_func)
            elif choice == "5":
                _handle_logs(active_pipeline, output_func)
            elif choice == "6":
                output_func("\nExiting Maintenance RAG Assistant. Goodbye.")
                return 0
            else:
                output_func("Invalid option. Please enter a number from 1 to 6.")
        except (EOFError, KeyboardInterrupt):
            output_func("\nOperation cancelled. Exiting.")
            return 0
        except ValidationError as exc:
            msg = "; ".join(err.get("msg", "Invalid input.") for err in exc.errors())
            output_func(f"Input validation error: {msg}")
        except (ValueError, EmbeddingError, VectorStoreError) as exc:
            output_func(f"Error: {exc}")
        except OSError as exc:
            output_func(f"Filesystem error: {exc}")
        except Exception as exc:  # pragma: no cover - defensive CLI guard
            output_func(f"Unexpected error: {exc}")


def main() -> None:
    """Entry point invoked when running `python main.py`."""
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
