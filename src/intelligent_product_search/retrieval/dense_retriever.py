from typing import TYPE_CHECKING

import numpy as np

from .dense_index import DenseIndex

if TYPE_CHECKING:
    from .encoder import DenseEncoder


class DenseRetriever:
    """Encode query text and search the already loaded catalog index."""

    def __init__(
        self,
        encoder: "DenseEncoder",
        index: DenseIndex,
    ) -> None:
        self.encoder = encoder
        self.index = index

    def encode_query(self, query: str) -> np.ndarray:
        """Encode one raw query for exact index search."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Expected a non-empty query string.")
        return self.encoder.encode_queries([query])[0]

    def score(self, query: str) -> np.ndarray:
        return self.index.score(self.encode_query(query))

    def search(
        self,
        query: str,
        k: int = 50,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.index.search(self.encode_query(query), k)
