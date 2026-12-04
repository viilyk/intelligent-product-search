from pathlib import Path

import numpy as np

from .dense_persistence import load_index, validate_index_arrays
from .top_k import select_top_k


class DenseIndex:
    """Exact cosine search over aligned, pre-normalized catalog embeddings."""

    def __init__(
        self,
        embeddings: np.ndarray,
        product_ids: np.ndarray,
    ):
        validate_index_arrays(embeddings, product_ids)
        self.embeddings = embeddings
        self.product_ids = product_ids

    @classmethod
    def load(cls, path: Path, identity: dict, expected_ids: np.ndarray) -> "DenseIndex":
        """Open an existing catalog cache with its original provenance checks."""
        return cls(*load_index(path, identity, expected_ids))

    def score(
        self,
        query_embedding: np.ndarray,
    ) -> np.ndarray:
        if (
            not isinstance(query_embedding, np.ndarray)
            or query_embedding.shape != (self.embeddings.shape[1],)
            or query_embedding.dtype.kind != "f"
        ):
            raise ValueError("Expected a floating-point query vector matching the index dimension.")
        if not np.isclose(np.linalg.norm(query_embedding.astype(np.float64)), 1, rtol=0, atol=1e-5):
            raise ValueError("Query embedding must be a finite unit vector.")
        return self.embeddings @ query_embedding.astype(np.float32, copy=False)

    def search(
        self,
        query_embedding: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = self.score(query_embedding)

        indices = select_top_k(
            scores,
            self.product_ids,
            k,
            positive_only=False,
        )

        return self.product_ids[indices], scores[indices]
