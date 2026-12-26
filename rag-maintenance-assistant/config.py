"""Centralized configuration for the Maintenance RAG Assistant (Task 4).

All filesystem paths are resolved relative to this project directory so the
application behaves identically regardless of the caller's working directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"
VECTOR_DB_DIR = BASE_DIR / "vector_db"
LOGS_DIR = BASE_DIR / "logs"
OUTPUTS_DIR = BASE_DIR / "outputs"
QUERY_LOGS_PATH = LOGS_DIR / "query_logs.jsonl"
LATEST_OUTPUT_PATH = OUTPUTS_DIR / "latest_rag_output.json"

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "maintenance_documents"
DEFAULT_CHUNK_SIZE_TOKENS = 500
DEFAULT_CHUNK_OVERLAP_TOKENS = 100
DEFAULT_TOP_K = 4
# ChromaDB cosine distance: 0.0 = identical, 1.0 = orthogonal, 2.0 = opposite.
# Chunks with distance > 0.65 (cosine similarity < 0.35) are excluded.
DEFAULT_MAX_COSINE_DISTANCE = 0.65
DEFAULT_GROQ_TIMEOUT_SECONDS = 30.0
DEFAULT_GROQ_MAX_TOKENS = 1024

PLACEHOLDER_API_KEYS = frozenset(
    {
        "your_groq_api_key_here",
        "your_api_key_here",
        "changeme",
        "replace_me",
    }
)


def is_placeholder_api_key(value: str | None) -> bool:
    """Return True if an API key is missing, blank, or a known placeholder."""
    if value is None:
        return True
    cleaned = value.strip()
    return not cleaned or cleaned.lower() in PLACEHOLDER_API_KEYS


def _parse_int(
    env_name: str,
    raw: str | None,
    default: int,
    *,
    min_value: int,
    max_value: int,
) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{env_name} must be an integer, got '{raw}'.") from exc
    if not (min_value <= value <= max_value):
        raise ValueError(
            f"{env_name} must be between {min_value} and {max_value}, got {value}."
        )
    return value


def _parse_float(
    env_name: str,
    raw: str | None,
    default: float,
    *,
    min_value: float,
    max_value: float,
) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a number, got '{raw}'.") from exc
    if not (min_value <= value <= max_value):
        raise ValueError(
            f"{env_name} must be between {min_value} and {max_value}, got {value}."
        )
    return value


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings loaded from environment variables and defaults."""

    groq_api_key: str | None = field(default=None, repr=False)
    groq_model: str = DEFAULT_GROQ_MODEL
    groq_base_url: str = DEFAULT_GROQ_BASE_URL
    groq_timeout_seconds: float = DEFAULT_GROQ_TIMEOUT_SECONDS
    groq_max_tokens: int = DEFAULT_GROQ_MAX_TOKENS

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size_tokens: int = DEFAULT_CHUNK_SIZE_TOKENS
    chunk_overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS

    chroma_collection_name: str = DEFAULT_COLLECTION_NAME
    top_k: int = DEFAULT_TOP_K
    max_cosine_distance: float = DEFAULT_MAX_COSINE_DISTANCE

    documents_dir: Path = DOCUMENTS_DIR
    vector_db_dir: Path = VECTOR_DB_DIR
    logs_dir: Path = LOGS_DIR
    outputs_dir: Path = OUTPUTS_DIR
    query_logs_path: Path = QUERY_LOGS_PATH
    latest_output_path: Path = LATEST_OUTPUT_PATH


def load_settings(env_file: Path | None = None) -> Settings:
    """Load `.env` explicitly from the project directory (or `env_file`) into `Settings`.

    Uses `dotenv_values()` rather than mutating global `os.environ` so:
    - `.env` is always resolved relative to `BASE_DIR`, independent of cwd.
    - A stale empty or placeholder `GROQ_API_KEY` in the shell never shadows a
      valid key stored in `.env`.
    - Repeated calls with an explicit `env_file` remain fully isolated.
    """
    target_env = (env_file if env_file is not None else BASE_DIR / ".env").resolve()
    file_values: dict[str, str | None] = (
        dotenv_values(target_env) if target_env.exists() else {}
    )
    allow_env_override = env_file is None

    def _get(env_name: str, *, reject_placeholder: bool = False) -> str | None:
        file_raw = file_values.get(env_name)
        file_clean = file_raw.strip() if isinstance(file_raw, str) and file_raw.strip() else None
        if allow_env_override:
            env_raw = os.getenv(env_name)
            env_clean = env_raw.strip() if env_raw and env_raw.strip() else None
            if env_clean is not None:
                if not reject_placeholder or not is_placeholder_api_key(env_clean):
                    return env_clean
                if file_clean is not None and not is_placeholder_api_key(file_clean):
                    return file_clean
                return env_clean
        return file_clean

    chunk_size = _parse_int(
        "CHUNK_SIZE_TOKENS",
        _get("CHUNK_SIZE_TOKENS"),
        DEFAULT_CHUNK_SIZE_TOKENS,
        min_value=50,
        max_value=4000,
    )
    chunk_overlap = _parse_int(
        "CHUNK_OVERLAP_TOKENS",
        _get("CHUNK_OVERLAP_TOKENS"),
        DEFAULT_CHUNK_OVERLAP_TOKENS,
        min_value=0,
        max_value=chunk_size - 1,
    )

    return Settings(
        groq_api_key=_get("GROQ_API_KEY", reject_placeholder=True),
        groq_model=_get("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
        groq_base_url=_get("GROQ_BASE_URL") or DEFAULT_GROQ_BASE_URL,
        groq_timeout_seconds=_parse_float(
            "GROQ_TIMEOUT_SECONDS",
            _get("GROQ_TIMEOUT_SECONDS"),
            DEFAULT_GROQ_TIMEOUT_SECONDS,
            min_value=1.0,
            max_value=300.0,
        ),
        groq_max_tokens=_parse_int(
            "GROQ_MAX_TOKENS",
            _get("GROQ_MAX_TOKENS"),
            DEFAULT_GROQ_MAX_TOKENS,
            min_value=64,
            max_value=8192,
        ),
        embedding_model=_get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        chunk_size_tokens=chunk_size,
        chunk_overlap_tokens=chunk_overlap,
        chroma_collection_name=(
            _get("CHROMA_COLLECTION_NAME") or DEFAULT_COLLECTION_NAME
        ),
        top_k=_parse_int("TOP_K", _get("TOP_K"), DEFAULT_TOP_K, min_value=1, max_value=20),
        max_cosine_distance=_parse_float(
            "MAX_COSINE_DISTANCE",
            _get("MAX_COSINE_DISTANCE"),
            DEFAULT_MAX_COSINE_DISTANCE,
            min_value=0.0,
            max_value=2.0,
        ),
    )
