import pandas as pd

from .validation import (
    METRIC_GROUP_COLUMNS,
    validate_metric_results,
)


def aggregate_metrics(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Compute query-level macro-averaged metrics."""

    validate_metric_results(results)

    return (
        results
        .groupby(
            METRIC_GROUP_COLUMNS,
            dropna=False,
            sort=True,
            observed=True,
        )
        .agg(
            mean=("value", "mean"),
            n_eligible=("eligible", "sum"),
            n_queries=("query_id", "size"),
        )
        .reset_index()
    )