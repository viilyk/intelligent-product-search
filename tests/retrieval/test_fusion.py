import numpy as np
import pytest

from intelligent_product_search.preprocessing.tokenizer import tokenize
from intelligent_product_search.retrieval.bm25 import BM25
from intelligent_product_search.retrieval.dense_index import DenseIndex
from intelligent_product_search.retrieval.dense_retriever import DenseRetriever
from intelligent_product_search.retrieval.fusion import (
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from intelligent_product_search.retrieval.inverted_index import InvertedIndex


@pytest.fixture(params=[reciprocal_rank_fusion, weighted_score_fusion])
def fuse(request):
    return request.param


def ranking(ids, scores):
    return np.array(ids, dtype=np.int64), np.array(scores, dtype=np.float64)


@pytest.mark.parametrize(
    "alpha,k,expected_ids,expected_scores",
    [
        (0.5, 0, [20, 30, 40, 10], [3 / 4, 1 / 2, 1 / 4, 1 / 6]),
        (
            0.75, 10, [20, 30, 10, 40],
            [3 / 48 + 1 / 44, 3 / 44, 3 / 52, 1 / 48],
        ),
        (
            0.5, 60, [20, 30, 40, 10],
            [1 / 124 + 1 / 122, 1 / 122, 1 / 124, 1 / 126],
        ),
    ],
)
def test_rrf_uses_one_based_ranks(alpha, k, expected_ids, expected_scores):
    sparse = ranking([30, 20, 10], [10, 4, 1])
    dense = ranking([20, 40], [0.8, -0.5])

    ids, scores = reciprocal_rank_fusion(sparse, dense, alpha=alpha, k=k)

    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_allclose(scores, expected_scores)


def test_rrf_is_invariant_to_source_scores():
    sparse = ranking([2, 3], [3, 1])
    dense = ranking([3, 1], [1, -0.5])
    expected_ids, expected_scores = reciprocal_rank_fusion(sparse, dense)

    ids, scores = reciprocal_rank_fusion(
        ranking([2, 3], [100, 100]), ranking([3, 1], [-0.5, -1])
    )

    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(scores, expected_scores)


@pytest.mark.parametrize(
    "alpha,expected_ids,expected_scores",
    [
        (0.5, [20, 30, 40, 10], [0.75, 0.5, 0.125, 0]),
        (0.75, [30, 20, 40, 10], [0.75, 0.625, 0.0625, 0]),
    ],
)
def test_score_fusion_normalizes_each_source_and_accumulates_shared_scores(
    alpha, expected_ids, expected_scores
):
    # Independent ranges map sparse scores to [1, 0.5, 0] and dense to [1, 0.25, 0].
    sparse = ranking([30, 20, 10], [6, 2, -2])
    dense = ranking([20, 40, 30], [3, 0, -1])

    ids, scores = weighted_score_fusion(sparse, dense, alpha=alpha)

    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(scores, expected_scores)


def test_score_fusion_maps_constant_and_singleton_lists_to_one():
    ids, scores = weighted_score_fusion(
        ranking([9, 3, 1], [-7, -7, -7]), ranking([3], [0]), alpha=0.25
    )

    np.testing.assert_array_equal(ids, [3, 1, 9])
    np.testing.assert_array_equal(scores, [1, 0.25, 0.25])


@pytest.mark.parametrize("top_k,expected_ids", [(0, []), (1, [1]), (10, [1, 9, 2, 8])])
def test_fusion_orders_score_ties_by_id_and_limits_output(fuse, top_k, expected_ids):
    sparse = ranking([9, 8], [2, 1])
    dense = ranking([1, 2], [1, 0])

    ids, scores = fuse(sparse, dense, top_k=top_k)

    np.testing.assert_array_equal(ids, expected_ids)
    assert ids.shape == scores.shape == (len(expected_ids),)
    assert ids.dtype == np.int64
    assert scores.dtype == np.float64


@pytest.mark.parametrize("sparse_present,dense_present", [(False, False), (True, False),
                                                         (False, True)])
def test_fusion_handles_empty_sources(fuse, sparse_present, dense_present):
    empty = ranking([], [])
    singleton = ranking([17], [-2])
    ids, scores = fuse(
        singleton if sparse_present else empty,
        singleton if dense_present else empty,
        alpha=0.25,
    )

    if sparse_present or dense_present:
        weight = 0.25 if sparse_present else 0.75
        expected_score = weight / 61 if fuse is reciprocal_rank_fusion else weight
        np.testing.assert_array_equal(ids, [17])
        np.testing.assert_allclose(scores, [expected_score])
    else:
        assert ids.shape == scores.shape == (0,)
        assert ids.dtype == np.int64
        assert scores.dtype == np.float64


@pytest.mark.parametrize("alpha,expected_ids", [(0, [9, 2]), (1, [2, 9])])
def test_fusion_preserves_zero_weight_candidates(fuse, alpha, expected_ids):
    ids, scores = fuse(ranking([2], [4]), ranking([9], [-2]), alpha=alpha)

    np.testing.assert_array_equal(ids, expected_ids)
    assert scores[0] > 0
    assert scores[1] == 0


@pytest.mark.parametrize("alpha", [-0.01, 1.01, np.nan, np.inf, -np.inf])
def test_fusion_rejects_invalid_weights(fuse, alpha):
    with pytest.raises(ValueError, match="alpha"):
        fuse(ranking([], []), ranking([], []), alpha=alpha)


@pytest.mark.parametrize("k", [-1, np.nan, np.inf, -np.inf])
def test_rrf_rejects_invalid_smoothing(k):
    with pytest.raises(ValueError, match="finite and non-negative"):
        reciprocal_rank_fusion(ranking([], []), ranking([], []), k=k)


@pytest.mark.parametrize("integer_type", [int, np.int32, np.int64, np.uint64])
@pytest.mark.parametrize("count", [0, 1, 5])
def test_fusion_accepts_nonnegative_integer_top_k(fuse, integer_type, count):
    ids, _ = fuse(ranking([9, 3], [2, 1]), ranking([], []), top_k=integer_type(count))

    np.testing.assert_array_equal(ids, [9, 3][:count])


@pytest.mark.parametrize(
    "top_k",
    [
        -1,
        np.int64(-1),
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        0.0,
        1.0,
        1.5,
        np.float32(0),
        np.float64(1),
        np.float32(1.5),
        np.nan,
        np.inf,
    ],
)
def test_fusion_rejects_invalid_top_k(fuse, top_k):
    with pytest.raises(ValueError, match="top_k must be a non-negative integer"):
        fuse(ranking([], []), ranking([], []), top_k=top_k)


def test_fusion_accepts_retriever_outputs_without_mutating_them(fuse):
    class Encoder:
        def encode_queries(self, texts):
            return np.array([[1, 0]], dtype=np.float32)

    ids = np.array([3, 8, 1], dtype=np.int64)
    sparse_index = InvertedIndex.build(ids, ["desk", "oak", "oak"], tokenize)
    sparse = BM25(sparse_index, tokenize).search("oak")
    dense_index = DenseIndex(
        np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32), ids
    )
    dense = DenseRetriever(Encoder(), dense_index).search("oak")
    originals = [array.copy() for array in (*sparse, *dense)]

    fused_ids, fused_scores = fuse(sparse, dense)

    np.testing.assert_array_equal(np.sort(fused_ids), [1, 3, 8])
    assert np.isfinite(fused_scores).all()
    assert fused_scores.dtype == np.float64
    for actual, original in zip((*sparse, *dense), originals, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_score_fusion_normalizes_extreme_finite_scores():
    limit = np.finfo(np.float64).max
    with np.errstate(over="raise", invalid="raise"):
        ids, scores = weighted_score_fusion(
            ranking([3, 2, 1], [limit, 0, -limit]), ranking([], []), alpha=1
        )

    np.testing.assert_array_equal(ids, [3, 2, 1])
    np.testing.assert_array_equal(scores, [1, 0.5, 0])
