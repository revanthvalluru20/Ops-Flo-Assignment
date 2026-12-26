"""Tests for local Sentence Transformers embedding generation."""

from __future__ import annotations

import numpy as np
import pytest

from embeddings import EmbeddingError, LocalEmbeddingGenerator


class _FakeModel:
    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        return np.array([[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32)


def test_local_embedding_generator_real_cached_model() -> None:
    """Runs against the local cached all-MiniLM-L6-v2 model (no paid API)."""
    generator = LocalEmbeddingGenerator()
    chunk_vecs = generator.embed_texts(
        [
            "Motor overheating can be caused by blocked cooling fins.",
            "Conveyor belt misalignment causes edge wear.",
        ]
    )
    query_vec = generator.embed_query("Why is the motor overheating?")

    assert len(chunk_vecs) == 2
    assert len(chunk_vecs[0]) == 384
    assert len(chunk_vecs[1]) == 384
    assert len(query_vec) == 384
    assert generator.dimension == 384

    # Relevant motor chunk should be closer (higher dot product since normalized).
    sim_motor = float(np.dot(query_vec, chunk_vecs[0]))
    sim_conveyor = float(np.dot(query_vec, chunk_vecs[1]))
    assert sim_motor > sim_conveyor


def test_embedding_rejects_empty_and_non_finite_outputs() -> None:
    gen = LocalEmbeddingGenerator(_model_instance=_FakeModel())
    assert gen.embed_texts([]) == []

    with pytest.raises(EmbeddingError):
        gen.embed_query("   ")
    with pytest.raises(EmbeddingError):
        gen.embed_texts(["valid", "   "])

    class _NaNModel:
        def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
            return np.array([[float("nan"), 0.0]], dtype=np.float32)

    nan_gen = LocalEmbeddingGenerator(_model_instance=_NaNModel())
    with pytest.raises(EmbeddingError):
        nan_gen.embed_query("test")
