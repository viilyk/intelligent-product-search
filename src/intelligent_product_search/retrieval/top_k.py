from numbers import Integral

import numpy as np

def select_top_k(
    scores: np.ndarray,
    product_ids: np.ndarray,
    k: int,
) -> np.ndarray:
    """Return internal document IDs in ranked order."""

    if (
        isinstance(k, bool)
        or not isinstance(k, Integral)
        or k <= 0
    ):
        raise ValueError("k must be a positive integer.")

    if (
        scores.ndim != 1
        or product_ids.ndim != 1
        or scores.shape != product_ids.shape
    ):
        raise ValueError(
            "Scores and product IDs must be aligned 1D arrays."
        )

    candidates = np.flatnonzero(scores > 0)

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

    order = np.lexsort((
        product_ids[candidates],
        -scores[candidates],
    ))

    return candidates[order]