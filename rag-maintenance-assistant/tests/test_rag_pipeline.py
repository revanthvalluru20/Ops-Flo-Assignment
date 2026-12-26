"""End-to-end RAG pipeline tests using isolated ChromaDB and mocked Groq LLM."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from config import Settings
from embeddings import LocalEmbeddingGenerator
from llm_client import GroqLLMClient, MissingAPIKeyError
from rag_pipeline import INSUFFICIENT_CONTEXT_MESSAGE, MaintenanceRAGPipeline
from vector_store import ChromaVectorStore


class _DeterministicEmbedder:
    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        vectors = []
        for text in texts:
            low = text.lower()
            if "motor" in low or "overheat" in low or "cooling" in low:
                vectors.append([1.0, 0.0, 0.0])
            elif "belt" in low or "conveyor" in low:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


def _make_settings(tmp_path: Path, api_key: str | None = "dummy-mock-token") -> Settings:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        groq_api_key=api_key,
        groq_model="openai/gpt-oss-20b",
        embedding_model="mock-local",
        chunk_size_tokens=200,
        chunk_overlap_tokens=40,
        chroma_collection_name="pipeline_test",
        top_k=3,
        max_cosine_distance=0.4,
        documents_dir=docs_dir,
        vector_db_dir=tmp_path / "vector_db",
        logs_dir=tmp_path / "logs",
        outputs_dir=tmp_path / "outputs",
        query_logs_path=tmp_path / "logs" / "query_logs.jsonl",
        latest_output_path=tmp_path / "outputs" / "latest_rag_output.json",
    )


def _mock_groq_factory(answer_text: str):
    class _FakeOpenAI:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=answer_text))],
                model="openai/gpt-oss-20b",
                usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            )

    return lambda: GroqLLMClient(api_key="dummy-mock-token", _client_override=_FakeOpenAI())


def test_rag_pipeline_grounded_answer_citations_and_logs(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    (settings.documents_dir / "motor_notes.txt").write_text(
        "Motor overheating can result from blocked cooling fins and restricted airflow.",
        encoding="utf-8",
    )

    pipeline = MaintenanceRAGPipeline(
        settings,
        embedding_generator=LocalEmbeddingGenerator(_model_instance=_DeterministicEmbedder()),
        vector_store=ChromaVectorStore(
            persist_dir=settings.vector_db_dir,
            collection_name=settings.chroma_collection_name,
        ),
        llm_client_factory=_mock_groq_factory(
            "Blocked cooling fins can cause motor overheating [motor_notes.txt, N/A (text file)]."
        ),
    )

    report = pipeline.ingest_documents()
    assert report.total_chunks_stored == 1

    # Re-ingesting unchanged document should skip without duplicating chunks.
    report_second = pipeline.ingest_documents()
    assert report_second.total_chunks_stored == 0
    assert report_second.processed_documents[0].status == "skipped_unchanged"
    assert pipeline.vector_store.count() == 1

    result = pipeline.answer_question("What causes motor overheating?")
    assert result.status == "answered"
    assert "motor_notes.txt" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].source_filename == "motor_notes.txt"

    logs = pipeline.get_recent_logs(limit=5)
    assert len(logs) == 1
    assert logs[0].llm_status == "answered"
    assert "dummy-mock-token" not in settings.query_logs_path.read_text(encoding="utf-8")
    assert settings.latest_output_path.exists()


def test_rag_pipeline_insufficient_context_skips_llm(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    (settings.documents_dir / "belt_notes.txt").write_text(
        "Conveyor belt misalignment creates edge wear.",
        encoding="utf-8",
    )

    llm_called = {"flag": False}

    def _fail_if_called():
        llm_called["flag"] = True
        raise AssertionError("LLM must not be called when retrieved context is empty.")

    pipeline = MaintenanceRAGPipeline(
        settings,
        embedding_generator=LocalEmbeddingGenerator(_model_instance=_DeterministicEmbedder()),
        vector_store=ChromaVectorStore(
            persist_dir=settings.vector_db_dir,
            collection_name=settings.chroma_collection_name,
        ),
        llm_client_factory=_fail_if_called,
    )
    pipeline.ingest_documents()

    result = pipeline.answer_question("What is the capital of Mars?")
    assert result.status == "insufficient_context"
    assert result.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert llm_called["flag"] is False
    assert pipeline.get_recent_logs()[0].llm_status == "skipped_insufficient_context"


def test_rag_pipeline_reports_missing_api_key_without_fabricating_answer(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, api_key=None)
    (settings.documents_dir / "motor_notes.txt").write_text(
        "Motor bearing inspection checks noise and vibration.",
        encoding="utf-8",
    )

    def _missing_key_factory():
        raise MissingAPIKeyError("GROQ_API_KEY is missing.")

    pipeline = MaintenanceRAGPipeline(
        settings,
        embedding_generator=LocalEmbeddingGenerator(_model_instance=_DeterministicEmbedder()),
        vector_store=ChromaVectorStore(
            persist_dir=settings.vector_db_dir,
            collection_name=settings.chroma_collection_name,
        ),
        llm_client_factory=_missing_key_factory,
    )
    pipeline.ingest_documents()

    result = pipeline.answer_question("How do I inspect motor bearings?")
    assert result.status == "llm_error"
    assert "no fabricated answer" in result.answer.lower()
    assert result.error_message == "GROQ_API_KEY is missing."
    assert pipeline.get_recent_logs()[0].llm_status == "error"
