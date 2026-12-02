from collections.abc import Mapping, Sequence, Set
from numbers import Integral
import numpy as np
import pandas as pd

Predictions = Mapping[int, Sequence[int]]

METRIC_GROUP_COLUMNS = [
    "config_id",
    "split",
    "metric",
    "k",
    "pool_size",
]

def validate_predictions(
    predictions: Predictions,
    query_ids: Set[int],
    catalog_ids: Set[int],
    max_depth: int,
) -> None:
    """Validate ranked predictions against queries and catalog."""

    if validate_positive_integer(max_depth, "max_depth"):
        raise ValueError("max_depth must be positive.")

    actual_query_ids = set(predictions)

    missing = query_ids - actual_query_ids
    unexpected = actual_query_ids - query_ids

    if missing:
        raise ValueError(
            f"Prediction query mismatch: {len(missing)} missing."
        )
    
    if unexpected:
        raise ValueError(
            f"Prediction query mismatch:{len(unexpected)} unexpected."
        )

    for query_id, ranked_ids in predictions.items():
        if len(ranked_ids) > max_depth:
            raise ValueError(
                f"Query {query_id}: maximum depth exceeded."
            )

        unique_ids = set(ranked_ids)

        if len(unique_ids) != len(ranked_ids):
            raise ValueError(
                f"Query {query_id}: duplicate product IDs."
            )

        unknown_ids = unique_ids - catalog_ids

        if unknown_ids:
            raise ValueError(
                f"Query {query_id}: unknown product IDs: "
                f"{sorted(unknown_ids)[:10]}."
            )
        

def validate_reranking(
    predictions: Predictions,
    candidate_pools: Predictions,
    ranking_depth: int,
) -> None:
    """Validate reranking output against candidate pools."""

    validate_positive_integer(
        ranking_depth, "ranking_depth"
    )

    if set(predictions) != set(candidate_pools):
        raise ValueError(
            "Predictions and candidate pools "
            "have different query IDs."
        )

    for query_id, ranked_ids in predictions.items():
        candidate_ids = candidate_pools[query_id]

        outside_pool = set(ranked_ids) - set(candidate_ids)

        if outside_pool:
            raise ValueError(
                f"Query {query_id}: products outside "
                f"candidate pool: {sorted(outside_pool)[:10]}."
            )

        expected_length = min(
            len(candidate_ids),
            ranking_depth,
        )

        if len(ranked_ids) != expected_length:
            raise ValueError(
                f"Query {query_id}: expected "
                f"{expected_length} ranked products, "
                f"got {len(ranked_ids)}."
            )


def validate_positive_integer(
    value: int,
    name: str,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be a positive integer."
        )


def _validate_cutoffs(
    values: Sequence[int],
    name: str,
) -> None:
    if len(values) == 0:
        raise ValueError(f"{name} must not be empty.")

    for value in values:
        validate_positive_integer(value, name)

    if len(set(values)) != len(values):
        raise ValueError(
            f"{name} must not contain duplicates."
        )


def validate_retrieval_parameters(
    retrieval_depth: int,
    retrieval_cutoffs: Sequence[int],
    ranking_cutoffs: Sequence[int],
    pool_sizes: Sequence[int],
) -> None:
    """Validate retrieval evaluation parameters."""

    validate_positive_integer(
        retrieval_depth, "retrieval_depth"
    )

    _validate_cutoffs(
        retrieval_cutoffs, "retrieval_cutoffs"
    )
    _validate_cutoffs(
        ranking_cutoffs, "ranking_cutoffs"
    )
    _validate_cutoffs(
        pool_sizes, "pool_sizes"
    )

    if max(retrieval_cutoffs) > retrieval_depth:
        raise ValueError(
            "Retrieval cutoff exceeds retrieval depth."
        )

    if max(ranking_cutoffs) > retrieval_depth:
        raise ValueError(
            "Ranking cutoff exceeds retrieval depth."
        )

    if max(pool_sizes) > retrieval_depth:
        raise ValueError(
            "Pool size exceeds retrieval depth."
        )

    if max(ranking_cutoffs) > min(pool_sizes):
        raise ValueError(
            "Ranking cutoff exceeds the smallest pool size."
        )


def validate_ranking_parameters(
    pool_size: int,
    ranking_depth: int,
    ranking_cutoffs: Sequence[int],
) -> None:
    """Validate ranking evaluation parameters."""

    validate_positive_integer(pool_size, "pool_size")
    validate_positive_integer(
        ranking_depth, "ranking_depth"
    )
    _validate_cutoffs(
        ranking_cutoffs, "ranking_cutoffs"
    )

    if ranking_depth > pool_size:
        raise ValueError(
            "Ranking depth exceeds pool size."
        )

    if max(ranking_cutoffs) > ranking_depth:
        raise ValueError(
            "Ranking cutoff exceeds ranking depth."
        )

    
def validate_metric_results(
    results: pd.DataFrame,
) -> None:
    """Validate per-query evaluation results."""

    required = {
        *METRIC_GROUP_COLUMNS,
        "query_id",
        "query_group_id",
        "value",
        "eligible",
    }

    missing = required - set(results.columns)

    if missing:
        raise ValueError(
            f"Missing result columns: {sorted(missing)}."
        )

    if results.empty:
        raise ValueError("Metric results must not be empty.")

    non_nullable = required - {"pool_size", "value"}

    if results[list(non_nullable)].isna().any().any():
        raise ValueError("Missing required metric metadata.")

    if results.duplicated(
        [*METRIC_GROUP_COLUMNS, "query_id"]
    ).any():
        raise ValueError("Duplicate per-query metric records.")

    if not pd.api.types.is_bool_dtype(results["eligible"]):
        raise ValueError("Eligibility must be boolean.")

    eligible = results["eligible"]
    values = results["value"]

    if not pd.api.types.is_numeric_dtype(values):
        raise ValueError("Metric values must be numeric.")

    if not np.isfinite(values[eligible]).all():
        raise ValueError("Eligible metric values must be finite.")

    if values[~eligible].notna().any():
        raise ValueError("Ineligible metric values must be NaN.")