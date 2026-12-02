import pandas as pd
import pytest

from intelligent_product_search.evaluation.validation import (
    validate_metric_results,
    validate_predictions,
    validate_ranking_parameters,
    validate_reranking,
    validate_retrieval_parameters,
)


@pytest.mark.parametrize(
    "predictions,message",
    [
        ({}, "missing"),
        ({1: [], 2: []}, "unexpected"),
        ({1: [10, 10]}, "duplicate product IDs"),
        ({1: [99]}, "unknown product IDs"),
        ({1: [10, 11, 12]}, "maximum depth exceeded"),
    ],
    ids=["missing-query", "unexpected-query", "duplicate", "unknown-product", "too-deep"],
)
def test_invalid_predictions(predictions, message):
    with pytest.raises(ValueError, match=message):
        validate_predictions(predictions, {1}, {10, 11, 12}, max_depth=2)


def test_empty_and_short_predictions_are_valid():
    validate_predictions({1: [], 2: [10]}, {1, 2}, {10}, max_depth=3)


@pytest.mark.parametrize("depth", [0, -1, True, 1.5, "2"])
def test_prediction_and_reranking_depth_must_be_positive_integers(depth):
    with pytest.raises(ValueError, match="max_depth"):
        validate_predictions({1: []}, {1}, {10}, max_depth=depth)
    with pytest.raises(ValueError, match="ranking_depth"):
        validate_reranking({1: []}, {1: []}, ranking_depth=depth)


@pytest.fixture
def retrieval_params():
    return dict(
        retrieval_depth=5, retrieval_cutoffs=[1, 5], ranking_cutoffs=[1, 2], pool_sizes=[2, 5]
    )


@pytest.fixture
def ranking_params():
    return dict(pool_size=5, ranking_depth=3, ranking_cutoffs=[1, 3])


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_retrieval_parameters_require_positive_integers(retrieval_params, value):
    for name in retrieval_params:
        invalid = value if name == "retrieval_depth" else [value]
        with pytest.raises(ValueError, match=name):
            validate_retrieval_parameters(**(retrieval_params | {name: invalid}))


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_ranking_parameters_require_positive_integers(ranking_params, value):
    for name in ranking_params:
        invalid = [value] if name == "ranking_cutoffs" else value
        with pytest.raises(ValueError, match=name):
            validate_ranking_parameters(**(ranking_params | {name: invalid}))


@pytest.mark.parametrize("values,message", [([], "empty"), ([2, 2], "duplicates")])
def test_cutoff_and_pool_sequences_are_nonempty_and_unique(
    retrieval_params, ranking_params, values, message
):
    for name in ["retrieval_cutoffs", "ranking_cutoffs", "pool_sizes"]:
        with pytest.raises(ValueError, match=rf"{name}.*{message}"):
            validate_retrieval_parameters(**(retrieval_params | {name: values}))
    with pytest.raises(ValueError, match=rf"ranking_cutoffs.*{message}"):
        validate_ranking_parameters(**(ranking_params | {"ranking_cutoffs": values}))


@pytest.mark.parametrize(
    "name,value,message",
    [
        ("retrieval_cutoffs", [6], "Retrieval cutoff exceeds retrieval depth"),
        ("ranking_cutoffs", [6], "Ranking cutoff exceeds retrieval depth"),
        ("pool_sizes", [6], "Pool size exceeds retrieval depth"),
        ("ranking_cutoffs", [3], "Ranking cutoff exceeds the smallest pool size"),
    ],
)
def test_invalid_retrieval_depth_relationships(retrieval_params, name, value, message):
    with pytest.raises(ValueError, match=message):
        validate_retrieval_parameters(**(retrieval_params | {name: value}))


@pytest.mark.parametrize(
    "name,value,message",
    [
        ("ranking_depth", 6, "Ranking depth exceeds pool size"),
        ("ranking_cutoffs", [4], "Ranking cutoff exceeds ranking depth"),
    ],
)
def test_invalid_ranking_depth_relationships(ranking_params, name, value, message):
    with pytest.raises(ValueError, match=message):
        validate_ranking_parameters(**(ranking_params | {name: value}))


def test_equal_requested_depths_cutoffs_and_pool_sizes_are_valid():
    validate_retrieval_parameters(3, [3], [3], [3])
    validate_ranking_parameters(3, 3, [3])


@pytest.mark.parametrize(
    "predictions,pool,message",
    [
        ({}, {1: []}, "different query IDs"),
        ({1: [], 2: []}, {1: []}, "different query IDs"),
        ({1: [99]}, {1: [10]}, "outside candidate pool"),
        ({1: [10]}, {1: [10, 11, 12]}, "expected 2 ranked products, got 1"),
        ({1: [10, 11, 12]}, {1: [10, 11, 12]}, "expected 2 ranked products, got 3"),
        ({1: []}, {1: [10]}, "expected 1 ranked products, got 0"),
    ],
    ids=["missing", "unexpected", "outside", "under-depth", "over-depth", "incomplete-short"],
)
def test_invalid_reranking(predictions, pool, message):
    with pytest.raises(ValueError, match=message):
        validate_reranking(predictions, pool, ranking_depth=2)


def test_valid_reranking_with_empty_short_and_full_pools():
    validate_reranking(
        {1: [], 2: [10], 3: [12, 11]},
        {1: [], 2: [10], 3: [10, 11, 12]},
        ranking_depth=2,
    )


@pytest.fixture
def results():
    return pd.DataFrame(
        [
            ("run", "test", "strict_recall", 2, None, 1, 1, 0.0, True),
            ("run", "test", "strict_recall", 2, None, 2, 2, float("nan"), False),
        ],
        columns=["config_id", "split", "metric", "k", "pool_size", "query_id",
                 "query_group_id", "value", "eligible"],
    )


def test_valid_metric_table_allows_null_pool_and_undefined_value(results):
    validate_metric_results(results)


@pytest.mark.parametrize("column", ["value", "query_group_id", "pool_size"])
def test_metric_table_requires_columns(results, column):
    with pytest.raises(ValueError, match=rf"Missing result columns.*{column}"):
        validate_metric_results(results.drop(columns=column))


@pytest.mark.parametrize("column", ["config_id", "split", "metric", "k", "query_id",
                                   "query_group_id", "eligible"])
def test_metric_table_requires_metadata(results, column):
    with pytest.raises(ValueError, match="Missing required metric metadata"):
        validate_metric_results(results.assign(**{column: None}))


def test_metric_table_rejects_empty_or_duplicate_records(results):
    with pytest.raises(ValueError, match="must not be empty"):
        validate_metric_results(results.iloc[:0])
    with pytest.raises(ValueError, match="Duplicate per-query"):
        validate_metric_results(pd.concat([results, results.iloc[[0]]]))


@pytest.mark.parametrize(
    "column,values,message",
    [
        ("eligible", [1, 0], "Eligibility must be boolean"),
        ("eligible", ["True", "False"], "Eligibility must be boolean"),
        ("value", ["0", "nan"], "Metric values must be numeric"),
        ("value", [float("nan"), float("nan")], "Eligible metric values must be finite"),
        ("value", [float("inf"), float("nan")], "Eligible metric values must be finite"),
        ("value", [0.0, 0.0], "Ineligible metric values must be NaN"),
    ],
    ids=["integer-flag", "string-flag", "string-value", "eligible-nan", "eligible-inf",
         "ineligible-zero"],
)
def test_metric_table_rejects_inconsistent_values(results, column, values, message):
    with pytest.raises(ValueError, match=message):
        validate_metric_results(results.assign(**{column: values}))
