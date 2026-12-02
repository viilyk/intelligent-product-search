import numpy as np
from numpy.typing import ArrayLike


def group_bootstrap_ci(
    values: ArrayLike,
    group_ids: ArrayLike,
    *,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Estimate a query-level mean and its group-aware bootstrap CI.

    Groups are sampled with replacement, preserving all eligible
    queries within each sampled group.

    Returns:
        Tuple of (estimate, lower_bound, upper_bound).
    """
    values = np.asarray(values, dtype=np.float64)
    group_ids = np.asarray(group_ids)

    if values.ndim != 1 or group_ids.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(values) == 0 or len(values) != len(group_ids):
        raise ValueError("Inputs must have equal non-zero lengths.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Values must be finite.")

    if not np.issubdtype(group_ids.dtype, np.integer):
        raise ValueError("Group IDs must be integers.")

    if (
        isinstance(n_resamples, (bool, np.bool_))
        or not isinstance(n_resamples, (int, np.integer))
        or n_resamples <= 0
    ):
        raise ValueError("n_resamples must be a positive integer.")

    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    # Aggregate values and query counts within groups.
    groups, inverse = np.unique(group_ids, return_inverse=True)

    group_sums = np.bincount(inverse, weights=values)
    group_counts = np.bincount(inverse)

    # Sample groups with replacement.
    rng = np.random.default_rng(seed)
    n_groups = len(groups)

    samples = rng.integers(
        0,
        n_groups,
        size=(n_resamples, n_groups),
    )

    # Preserve query-level weighting in each bootstrap sample.
    sample_sums = group_sums[samples].sum(axis=1)
    sample_counts = group_counts[samples].sum(axis=1)

    bootstrap_means = sample_sums / sample_counts

    # Compute the percentile confidence interval.
    alpha = 1 - confidence_level

    lower, upper = np.quantile(
        bootstrap_means,
        [alpha / 2, 1 - alpha / 2],
    )

    return float(values.mean()), float(lower), float(upper)


def paired_group_bootstrap_ci(
    values_a: ArrayLike,
    values_b: ArrayLike,
    group_ids: ArrayLike,
    *,
    n_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Estimate a paired mean difference (B - A) and its bootstrap CI.

    Values must correspond to the same eligible queries
    in the same order.

    Returns:
        Tuple of (difference, lower_bound, upper_bound).
    """
    values_a = np.asarray(values_a, dtype=np.float64)
    values_b = np.asarray(values_b, dtype=np.float64)

    if values_a.ndim != 1 or values_b.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if values_a.shape != values_b.shape:
        raise ValueError("Paired inputs must have equal shapes.")

    if not (
        np.all(np.isfinite(values_a))
        and np.all(np.isfinite(values_b))
    ):
        raise ValueError("Values must be finite.")

    return group_bootstrap_ci(
        values_b - values_a,
        group_ids,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )