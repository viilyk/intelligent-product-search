import numpy as np
import pytest

from intelligent_product_search.retrieval.top_k import select_top_k

from .reference_bm25 import reference_top_k


@pytest.mark.parametrize(
    "scores,ids,k,expected",
    [
        pytest.param([2, 5, 5, 0, -4], [80, 90, 10, 5, 1], 1, [10], id="best-single"),
        pytest.param([5, 3, 3, 3, 0], [80, 90, 70, 10, 1], 3, [80, 10, 70],
                     id="boundary-tie"),
        pytest.param([2, 2, 2, 2], [90, 70, 10, 30], 2, [10, 30], id="all-positive-ties"),
        pytest.param([1, 3, -1, 0], [90, 70, 10, 30], 2, [70, 90], id="all-positive"),
        pytest.param([1, 3, -1, 0], [90, 70, 10, 30], 3, [70, 90], id="short"),
        pytest.param([1, 3, -1, 0], [90, 70, 10, 30], 10, [70, 90], id="above-catalog"),
        pytest.param([0, -4], [5, 3], 2, [], id="no-positive"),
        pytest.param([], [], 3, [], id="empty"),
        pytest.param([1, np.nextafter(1.0, 2.0)], [10, 20], 1, [20], id="near-tie"),
    ],
)
def test_select_top_k_known_rankings(scores, ids, k, expected):
    scores = np.asarray(scores, dtype=np.float64)
    ids = np.asarray(ids, dtype=np.int64)

    ranked = select_top_k(scores, ids, k)

    np.testing.assert_array_equal(ids[ranked], expected)


@pytest.mark.parametrize("k", [0, -1, True, False, np.bool_(True), 2.0, 1.5, "2", None])
def test_select_top_k_requires_positive_integer(k):
    with pytest.raises(ValueError, match="positive integer"):
        select_top_k(np.array([1.0]), np.array([4]), k)


@pytest.mark.parametrize(
    "scores,ids",
    [([1.0], [3, 4]), ([[1.0]], [3]), ([1.0], [[3]]), ([[1.0]], [[3]]), (1.0, 3)],
)
def test_select_top_k_requires_aligned_vectors(scores, ids):
    with pytest.raises(ValueError, match="aligned 1D arrays"):
        select_top_k(np.asarray(scores), np.asarray(ids), 1)


@pytest.mark.parametrize("distribution", ["continuous", "discrete"])
@pytest.mark.parametrize("seed", [23, 74, 912])
def test_randomized_top_k_matches_reference_without_mutating_inputs(distribution, seed):
    rng = np.random.default_rng(seed)
    ids = rng.choice(np.arange(100, 1000), size=49, replace=False)
    if distribution == "continuous":
        scores = rng.normal(size=len(ids))
    else:
        scores = rng.integers(-2, 4, size=len(ids)).astype(np.float64)

    original_scores, original_ids = scores.copy(), ids.copy()
    positive_count = int(np.count_nonzero(scores > 0))
    for k in (1, 3, 9, positive_count, positive_count + 1, len(ids) + 1):
        expected = reference_top_k(original_scores, original_ids, k)
        ranked = select_top_k(scores, ids, np.int64(k))

        np.testing.assert_array_equal(ids[ranked], expected)
        np.testing.assert_array_equal(scores, original_scores)
        np.testing.assert_array_equal(ids, original_ids)


@pytest.mark.parametrize(
    "k,positive_only,expected",
    [(4, False, [80, 10, 30, 2]), (20, False, [80, 10, 30, 2, 4, 90]), (20, True, [80])],
)
def test_top_k_filters_nonfinite_and_breaks_nonpositive_ties(k, positive_only, expected):
    scores = np.array([np.inf, -2, 0, np.nan, -2, 4, -np.inf, -0.0, -2])
    ids = np.array([1, 90, 30, 3, 4, 80, 7, 10, 2])
    ranked = select_top_k(scores, ids, k, positive_only=positive_only)
    np.testing.assert_array_equal(ids[ranked], expected)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_integer_score_order_at_dtype_limits(dtype):
    bounds = np.iinfo(dtype)
    scores = np.array([bounds.min, bounds.max, 1], dtype=dtype)
    ids = np.array([2, 3, 1])
    ranked = select_top_k(scores, ids, 4, positive_only=False)
    np.testing.assert_array_equal(ids[ranked], [3, 1, 2])


@pytest.mark.parametrize(
    "scores,ids,positive_only",
    [([1.0], np.array([1]), True),
     (np.array([1j]), np.array([1]), True),
     (np.array([1.0]), np.array([1.0]), True),
     (np.array([1.0]), np.array([1]), "false")],
)
def test_top_k_rejects_invalid_input_types(scores, ids, positive_only):
    with pytest.raises((ValueError, TypeError)):
        select_top_k(scores, ids, 1, positive_only=positive_only)
