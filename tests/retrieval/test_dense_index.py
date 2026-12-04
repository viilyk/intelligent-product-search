import numpy as np
import pytest

from intelligent_product_search.retrieval.dense_persistence import save_index
from intelligent_product_search.retrieval.dense_index import DenseIndex


@pytest.fixture
def index():
    return DenseIndex(
        np.array([[0, 1], [-1, 0], [0.6, 0.8], [0, -1], [1, 0]], dtype=np.float32),
        np.array([50, 20, 70, 10, 90], dtype=np.int64),
    )


def test_exact_cosine_and_id_alignment(index):
    query = np.array([1.0, 0.0], dtype=np.float32)
    scores = index.score(query)
    np.testing.assert_array_equal(scores, np.array([0, -1, 0.6, 0, 1], dtype=np.float32))
    ids, ranked = index.search(query, k=10)
    np.testing.assert_array_equal(ids, [90, 70, 10, 50, 20])
    np.testing.assert_array_equal(ranked, scores[[4, 2, 3, 0, 1]])
    assert ranked.dtype == np.float32

    ids, ranked = index.search(query, k=3)
    np.testing.assert_array_equal(ids, [90, 70, 10])
    np.testing.assert_array_equal(ranked, scores[[4, 2, 3]])


@pytest.mark.parametrize(
    "query",
    [
        [1.0, 0.0],
        np.array([[1.0, 0.0]]),
        np.array([1.0]),
        np.array([1, 0]),
        np.array([0.0, 0.0]),
        np.array([2.0, 0.0]),
        np.array([np.nan, 0.0]),
        np.array([np.inf, 0.0]),
    ],
)
def test_invalid_query(index, query):
    with pytest.raises(ValueError, match="query vector|Query embedding"):
        index.score(query)


@pytest.mark.parametrize(
    "embeddings,product_ids",
    [
        (np.empty((0, 2), dtype=np.float32), []),
        (np.ones((2, 1), dtype=np.float32), [4]),
        (np.ones((2, 1), dtype=np.float32), [4, 4]),
        (np.ones(2, dtype=np.float32), [4, 5]),
        (np.empty((2, 0), dtype=np.float32), [4, 5]),
        (np.ones((2, 1), dtype=np.float64), [4, 5]),
        (np.zeros((2, 1), dtype=np.float32), [4, 5]),
        (np.full((2, 1), np.nan, dtype=np.float32), [4, 5]),
    ],
)
def test_invalid_catalog(embeddings, product_ids):
    with pytest.raises(ValueError):
        DenseIndex(embeddings, np.array(product_ids, dtype=np.int64))


def test_load_reuses_persistence_and_checks_order(index, tmp_path):
    path = tmp_path / "catalog"
    identity = {"encoder": {"dimensions": 2}, "catalog_sha256": "test"}
    save_index(path, index.embeddings, index.product_ids, identity, {})
    loaded = DenseIndex.load(path, identity, index.product_ids)
    np.testing.assert_array_equal(loaded.embeddings, index.embeddings)
    np.testing.assert_array_equal(loaded.product_ids, index.product_ids)
    with pytest.raises(ValueError, match="order mismatch"):
        DenseIndex.load(path, identity, index.product_ids[::-1])
