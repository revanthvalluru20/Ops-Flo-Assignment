"""Local embedding generation using Sentence Transformers (all-MiniLM-L6-v2).

Uses local CPU/GPU inference with Hugging Face cache reuse. Never calls Gemini
or any paid external embedding API.
"""

from __future__ import annotations

import math
from typing import Any

from config import DEFAULT_EMBEDDING_MODEL


class EmbeddingError(RuntimeError):
    """Raised when loading the embedding model or generating embeddings fails."""


class LocalEmbeddingGenerator:
    """Generates normalized dense embeddings locally with a single shared model."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        _model_instance: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self._model: Any | None = _model_instance
        self._dimension: int | None = None

    def _load_model(self) -> Any:
        """Load the SentenceTransformer model lazily, preferring the local cache."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        # Prefer already-cached weights to avoid repeated network checks.
        try:
            self._model = SentenceTransformer(self.model_name, local_files_only=True)
            return self._model
        except Exception:
            pass

        try:
            self._model = SentenceTransformer(self.model_name, local_files_only=False)
            return self._model
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load local embedding model '{self.model_name}'. "
                "The first run requires an internet download and sufficient local memory. "
                f"Details: {exc}"
            ) from exc

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension (384 for all-MiniLM-L6-v2)."""
        if self._dimension is not None:
            return self._dimension
        model = self._load_model()
        getter = getattr(model, "get_sentence_embedding_dimension", None)
        if callable(getter):
            dim = getter()
            if isinstance(dim, int) and dim > 0:
                self._dimension = dim
                return dim
        sample = self.embed_query("dimension probe")
        self._dimension = len(sample)
        return self._dimension

    def _validate_vectors(self, vectors: list[list[float]], expected_count: int) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise EmbeddingError(
                f"Expected {expected_count} embedding vector(s), received {len(vectors)}."
            )
        expected_dim = self._dimension
        cleaned: list[list[float]] = []
        for idx, vec in enumerate(vectors):
            float_vec = [float(x) for x in vec]
            if not float_vec:
                raise EmbeddingError(f"Empty embedding vector returned at index {idx}.")
            if any(not math.isfinite(val) for val in float_vec):
                raise EmbeddingError(f"Non-finite value detected in embedding at index {idx}.")
            if expected_dim is None:
                expected_dim = len(float_vec)
            elif len(float_vec) != expected_dim:
                raise EmbeddingError(
                    f"Inconsistent embedding dimension at index {idx}: "
                    f"expected {expected_dim}, got {len(float_vec)}."
                )
            cleaned.append(float_vec)
        self._dimension = expected_dim
        return cleaned

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a batch of non-empty texts."""
        if not texts:
            return []
        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError(f"Cannot embed empty text at index {idx}.")

        model = self._load_model()
        try:
            raw_vectors = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = raw_vectors.tolist() if hasattr(raw_vectors, "tolist") else list(raw_vectors)
        except Exception as exc:
            raise EmbeddingError(
                f"Embedding generation failed for {len(texts)} text(s): {exc}"
            ) from exc

        return self._validate_vectors(vectors, expected_count=len(texts))

    def embed_query(self, query: str) -> list[float]:
        """Generate a normalized embedding vector for one user question."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return self.embed_texts([query.strip()])[0]
