import math
from collections.abc import Sequence

from .relevance import QueryQrels, relevance_gain
from .validation import validate_positive_integer


def recall_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Compute recall at cutoff k."""
    if validate_positive_integer(k, "k"):
        raise ValueError("k must be positive.")

    if not relevant_ids:
        return math.nan

    hits = len(relevant_ids.intersection(ranked_ids[:k]))

    return hits / len(relevant_ids)


def capped_recall_at_k(
    ranked_ids: Sequence[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Compute capped recall at cutoff k."""
    if validate_positive_integer(k, "k"):
        raise ValueError("k must be positive.")

    if not relevant_ids:
        return math.nan

    hits = len(relevant_ids.intersection(ranked_ids[:k]))

    return hits / min(k, len(relevant_ids))


def judged_at_k(
    ranked_ids: Sequence[int],
    query_qrels: QueryQrels,
    k: int,
) -> float:
    """Compute judgment coverage at cutoff k."""
    if validate_positive_integer(k, "k"):
        raise ValueError("k must be positive.")

    judged_count = sum(
        product_id in query_qrels
        for product_id in ranked_ids[:k]
    )

    return judged_count / k


def dcg_at_k(
    ranked_grades: Sequence[int],
    k: int,
) -> float:
    """Compute discounted cumulative gain at cutoff k."""
    if validate_positive_integer(k, "k"):
        raise ValueError("k must be positive.")

    return sum(
        relevance_gain(grade) / math.log2(rank + 1)
        for rank, grade in enumerate(ranked_grades[:k], start=1)
    )


def idcg_at_k(
    grades: Sequence[int],
    k: int,
) -> float:
    """Compute ideal discounted cumulative gain at cutoff k."""
    ideal_grades = sorted(grades, reverse=True)

    return dcg_at_k(ideal_grades, k)


def normalized_dcg(dcg: float, idcg: float) -> float:
    """Normalize DCG by its ideal value."""
    if idcg == 0:
        return math.nan

    return dcg / idcg