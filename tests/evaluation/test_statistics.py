from statistics import mean

import numpy as np
import pytest

from intelligent_product_search.evaluation.statistics import (
    group_bootstrap_ci,
    paired_group_bootstrap_ci,
)


def test_group_bootstrap_matches_naive_query_weighted_resampling():
    values = [0.125, 1.0, 0.25, 0.875, 0.0, 0.5]
    group_ids = [80, -5, 80, -5, 80, 14]
    groups = sorted(set(group_ids))
    n_resamples = 71
    seed = 123
    draws = np.random.default_rng(seed).integers(
        0, len(groups), size=(n_resamples, len(groups))
    )

    sample_means = []
    for draw in draws:
        sampled_queries = [
            value
            for group_index in draw
            for value, group in zip(values, group_ids, strict=True)
            if group == groups[group_index]
        ]
        sample_means.append(mean(sampled_queries))

    estimate, lower, upper = group_bootstrap_ci(
        values, group_ids, n_resamples=n_resamples, confidence_level=0.8, seed=seed
    )
    assert estimate == pytest.approx(mean(values))
    assert (lower, upper) == pytest.approx(np.quantile(sample_means, [0.1, 0.9]))


def test_group_bootstrap_uses_percentiles_with_query_weighted_samples(monkeypatch):
    class FixedDraws:
        def integers(self, low, high, size):
            assert (low, high, size) == (0, 2, (4, 2))
            return np.array([[0, 0], [1, 0], [0, 1], [1, 1]])

    monkeypatch.setattr(np.random, "default_rng", lambda seed: FixedDraws())

    # Draw means are 0, 3/4, 3/4, 1. The 25th and 75th percentiles interpolate
    # to 9/16 and 13/16, respectively.
    assert group_bootstrap_ci(
        [1.0, 0.0, 1.0, 1.0], [20, 10, 20, 20], n_resamples=4, confidence_level=0.5
    ) == pytest.approx((3 / 4, 9 / 16, 13 / 16))


def test_group_bootstrap_repeats_exactly_with_the_same_seed():
    values = [0.0, 0.25, 0.75, 1.0]
    groups = [3, 1, 3, 5]
    first = group_bootstrap_ci(values, groups, n_resamples=23, seed=91)
    assert group_bootstrap_ci(values, groups, n_resamples=23, seed=91) == first


@pytest.mark.parametrize(
    "values, groups, expected",
    [
        ([0.25, 0.25, 0.25], [2, 1, 2], 0.25),
        ([0.0, 0.25, 1.0], [4, 4, 4], 5 / 12),
    ],
    ids=["constant-values", "single-group"],
)
def test_group_bootstrap_degenerate_intervals(values, groups, expected):
    assert group_bootstrap_ci(values, groups, n_resamples=17) == pytest.approx(
        (expected, expected, expected)
    )


def test_paired_bootstrap_matches_group_bootstrap_on_query_differences():
    a = np.array([0.75, 0.25, 1.0, 0.5])
    b = np.array([0.5, 1.0, 0.75, 0.0])
    groups = [40, 10, 40, 40]
    options = {"n_resamples": 27, "confidence_level": 0.8, "seed": 17}

    paired = paired_group_bootstrap_ci(a, b, groups, **options)
    estimate, lower, upper = paired
    # B - A averages to -1/16 across queries and +5/24 across group means.
    assert estimate == pytest.approx(-1 / 16)
    assert paired == group_bootstrap_ci(b - a, groups, **options)
    assert paired_group_bootstrap_ci(a, b, groups, **options) == paired
    assert paired_group_bootstrap_ci(b, a, groups, **options) == pytest.approx(
        (-estimate, -upper, -lower)
    )


@pytest.mark.parametrize("difference", [0.0, 0.25], ids=["identical", "constant-difference"])
def test_paired_bootstrap_degenerate_intervals(difference):
    a = np.array([0.0, 0.25, 0.5, 0.75])
    groups = [9, 9, 12, 9]
    assert paired_group_bootstrap_ci(a, a + difference, groups, n_resamples=17) == (
        difference, difference, difference,
    )


@pytest.mark.parametrize(
    "values, groups, message",
    [
        ([[0.5]], [1], "one-dimensional"),
        ([0.5], [[1]], "one-dimensional"),
        ([], [], "equal non-zero lengths"),
        ([0.5, 0.25], [1], "equal non-zero lengths"),
        ([np.nan], [1], "Values must be finite"),
        ([np.inf], [1], "Values must be finite"),
        ([0.5], [1.0], "Group IDs must be integers"),
        ([0.5], [True], "Group IDs must be integers"),
        ([0.5], ["1"], "Group IDs must be integers"),
    ],
)
def test_group_bootstrap_rejects_invalid_input_arrays(values, groups, message):
    with pytest.raises(ValueError, match=message):
        group_bootstrap_ci(values, groups)


@pytest.mark.parametrize("n_resamples", [0, -1, 2.5, True, np.bool_(False)])
def test_group_bootstrap_rejects_invalid_resample_count(n_resamples):
    with pytest.raises(ValueError, match="n_resamples must be a positive integer"):
        group_bootstrap_ci([0.5], [1], n_resamples=n_resamples)


@pytest.mark.parametrize("confidence_level", [-0.1, 0.0, 1.0, 1.1, np.nan, np.inf])
def test_group_bootstrap_rejects_invalid_confidence_level(confidence_level):
    with pytest.raises(ValueError, match="confidence_level must be between 0 and 1"):
        group_bootstrap_ci([0.5], [1], confidence_level=confidence_level)


@pytest.mark.parametrize(
    "a, b, groups, options, message",
    [
        ([[0.5]], [0.5], [1], {}, "one-dimensional"),
        ([0.5], [[0.5]], [1], {}, "one-dimensional"),
        ([0.5, 0.25], [0.5], [1, 2], {}, "equal shapes"),
        ([np.inf], [0.5], [1], {}, "Values must be finite"),
        ([0.5], [np.nan], [1], {}, "Values must be finite"),
        ([], [], [], {}, "equal non-zero lengths"),
        ([0.5], [0.5], [1, 2], {}, "equal non-zero lengths"),
        ([0.5], [0.5], [[1]], {}, "one-dimensional"),
        ([0.5], [0.5], [1.0], {}, "Group IDs must be integers"),
        ([0.5], [0.5], [1], {"n_resamples": 0}, "n_resamples"),
        ([0.5], [0.5], [1], {"confidence_level": 1.0}, "confidence_level"),
    ],
)
def test_paired_bootstrap_rejects_invalid_inputs(a, b, groups, options, message):
    with pytest.raises(ValueError, match=message):
        paired_group_bootstrap_ci(a, b, groups, **options)
