"""Live sequential sparse and dense retrieval with existing fusion methods."""

from typing import Literal

from .bm25 import BM25
from .dense_retriever import DenseRetriever
from .fusion import Ranking, reciprocal_rank_fusion, weighted_score_fusion


class HybridRetriever:
    def __init__(
        self,
        sparse: BM25,
        dense: DenseRetriever,
        *,
        source_depth: int,
        method: Literal["rrf", "score"],
        alpha: float,
        rrf_k: int | None = None,
    ):
        if method not in ("rrf", "score") or (method == "rrf") != (rrf_k is not None):
            raise ValueError("Expected RRF with a smoothing parameter or score fusion without one.")
        self.sparse = sparse
        self.dense = dense
        self.source_depth = source_depth
        self.method = method
        self.alpha = alpha
        self.rrf_k = rrf_k

    def search_sources(self, query: str) -> tuple[Ranking, Ranking]:
        sparse = self.sparse.search(query, k=self.source_depth)
        dense = self.dense.search(query, k=self.source_depth)
        return sparse, dense

    def fuse(self, sparse: Ranking, dense: Ranking, k: int = 50) -> Ranking:
        if self.rrf_k is not None:
            return reciprocal_rank_fusion(sparse, dense, alpha=self.alpha, k=self.rrf_k, top_k=k)
        return weighted_score_fusion(sparse, dense, alpha=self.alpha, top_k=k)

    def search(self, query: str, k: int = 50) -> Ranking:
        return self.fuse(*self.search_sources(query), k=k)
