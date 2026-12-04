import numpy as np
import pytest

from intelligent_product_search.retrieval.dense_index import DenseIndex
from intelligent_product_search.retrieval.dense_retriever import DenseRetriever


def test_retriever_scores_and_searches_with_single_query_encoding():
    calls = []

    class Encoder:
        def encode_queries(self, texts):
            calls.append(texts)
            return np.array([[1, 0]], dtype=np.float32)

    index = DenseIndex(
        np.array([[0, -1], [-1, 0], [1, 0]], dtype=np.float32),
        np.array([7, 4, 9], dtype=np.int64),
    )
    retriever = DenseRetriever(Encoder(), index)
    np.testing.assert_array_equal(retriever.score("Oak Desk"), [0, -1, 1])
    ids, scores = retriever.search("Oak Desk", k=10)
    np.testing.assert_array_equal(ids, [9, 7, 4])
    np.testing.assert_array_equal(scores, [1, 0, -1])
    assert calls == [["Oak Desk"], ["Oak Desk"]]

    with pytest.raises(ValueError, match="non-empty"):
        retriever.search("  ")
    assert len(calls) == 2
