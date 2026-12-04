from numbers import Integral

import numpy as np


def select_top_k(
    scores: np.ndarray,
    product_ids: np.ndarray,
    k: int,
    *,
    positive_only: bool = True,
) -> np.ndarray:
    """Rank finite scores descending, using unique product IDs to break ties."""

    if (
        isinstance(k, bool)
        or not isinstance(k, Integral)
        or k <= 0
    ):
        raise ValueError("k must be a positive integer.")

    if (
        not isinstance(scores, np.ndarray)
        or not isinstance(product_ids, np.ndarray)
        or scores.ndim != 1
        or product_ids.ndim != 1
        or scores.shape != product_ids.shape
    ):
        raise ValueError(
            "Scores and product IDs must be aligned 1D arrays."
        )
    if scores.dtype.kind not in "fiu" or product_ids.dtype.kind not in "iu":
        raise ValueError("Expected real numeric scores and integer product IDs.")
    if not isinstance(positive_only, (bool, np.bool_)):
        raise TypeError("positive_only must be a boolean.")

    mask = np.isfinite(scores)

    if positive_only:
        mask &= scores > 0

    candidates = np.flatnonzero(mask)

    if len(candidates) > k:
        candidate_scores = scores[candidates]

        threshold_idx = len(candidates) - k

        threshold = np.partition(
            candidate_scores,
            threshold_idx,
        )[threshold_idx]

        above = candidates[
            candidate_scores > threshold
        ]

        tied = candidates[
            candidate_scores == threshold
        ]

        remaining = k - len(above)

        if len(tied) > remaining:
            selected = np.argpartition(
                product_ids[tied],
                remaining - 1,
            )[:remaining]

            tied = tied[selected]

        candidates = np.concatenate(
            [above, tied]
        )

    ranked_scores = scores[candidates]
    # Bitwise complement reverses integer order without overflow at dtype limits.
    descending_scores = -ranked_scores if scores.dtype.kind == "f" else ~ranked_scores
    order = np.lexsort((product_ids[candidates], descending_scores))

    return candidates[order]
