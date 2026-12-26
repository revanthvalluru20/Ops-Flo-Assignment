"""Semantic retrieval engine combining local query embeddings and ChromaDB."""

from __future__ import annotations

from config import DEFAULT_MAX_COSINE_DISTANCE, DEFAULT_TOP_K
from embeddings import LocalEmbeddingGenerator
from models import QuestionInput, RetrievalOutcome
from vector_store import ChromaVectorStore


class DocumentRetriever:
    """Retrieves and threshold-filters relevant maintenance document chunks."""

    def __init__(
        self,
        embedding_generator: LocalEmbeddingGenerator,
        vector_store: ChromaVectorStore,
        *,
        top_k: int = DEFAULT_TOP_K,
        max_cosine_distance: float = DEFAULT_MAX_COSINE_DISTANCE,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not (0.0 <= max_cosine_distance <= 2.0):
            raise ValueError("max_cosine_distance must be between 0.0 and 2.0.")
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store
        self.top_k = top_k
        self.max_cosine_distance = max_cosine_distance

    def retrieve(
        self,
        question: str,
        *,
        top_k: int | None = None,
        max_cosine_distance: float | None = None,
    ) -> RetrievalOutcome:
        """Validate question, embed locally, search ChromaDB, and filter by distance.

        ChromaDB is configured with cosine distance (`hnsw:space = "cosine"`):
        - `0.0` = identical direction (highest relevance, similarity = 1.0)
        - `1.0` = orthogonal (unrelated, similarity = 0.0)
        - `2.0` = opposite direction (similarity = -1.0)

        Only chunks with `distance <= max_cosine_distance` are accepted.
        """
        validated = QuestionInput(question=question)
        effective_top_k = top_k if top_k is not None else self.top_k
        effective_threshold = (
            max_cosine_distance
            if max_cosine_distance is not None
            else self.max_cosine_distance
        )
        if effective_top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not (0.0 <= effective_threshold <= 2.0):
            raise ValueError("max_cosine_distance must be between 0.0 and 2.0.")

        query_embedding = self.embedding_generator.embed_query(validated.question)
        candidates = self.vector_store.query(query_embedding, top_k=effective_top_k)

        accepted = []
        rejected_distances: list[float] = []
        for chunk in candidates:
            if not chunk.text.strip():
                continue
            if chunk.distance <= effective_threshold:
                accepted.append(chunk)
            else:
                rejected_distances.append(chunk.distance)

        closest_rejected = min(rejected_distances) if rejected_distances else None
        return RetrievalOutcome(
            question=validated.question,
            top_k=effective_top_k,
            distance_metric=self.vector_store.distance_metric,
            max_cosine_distance=effective_threshold,
            chunks=accepted,
            filtered_out_count=len(rejected_distances),
            closest_rejected_distance=closest_rejected,
        )
