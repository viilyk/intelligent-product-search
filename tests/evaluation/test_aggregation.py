import pandas as pd
import pytest

from intelligent_product_search.evaluation.aggregation import aggregate_metrics
from intelligent_product_search.evaluation.evaluator import evaluate_retrieval


GROUP_COLUMNS = ["config_id", "split", "metric", "k", "pool_size"]


@pytest.fixture
def results():
    return pd.DataFrame(
        [
            ("a", "train", "recall", 2, None, 1, 1, 1.0, True),
            ("a", "train", "recall", 2, None, 2, 1, 1.0, True),
            ("a", "train", "recall", 2, None, 3, 3, 0.0, True),
            ("a", "train", "recall", 2, None, 4, 4, float("nan"), False),
            ("a", "train", "recall", 1, None, 1, 1, 0.5, True),
            ("a", "test", "recall", 2, None, 5, 5, float("nan"), False),
            ("b", "train", "recall", 2, None, 1, 1, 0.75, True),
            ("a", "train", "judged", 2, None, 1, 1, 1.0, True),
            ("a", "train", "judged", 2, 2, 1, 1, 0.5, True),
            ("a", "train", "judged", 2, 4, 1, 1, 0.25, True),
        ],
        columns=[*GROUP_COLUMNS, "query_id", "query_group_id", "value", "eligible"],
    ).astype({"pool_size": "Int64"})


def test_aggregation_is_query_macro_and_preserves_every_group(results):
    expected = pd.DataFrame(
        [
            ("a", "train", "recall", 2, None, 2 / 3, 3, 4),
            ("a", "train", "recall", 1, None, 0.5, 1, 1),
            ("a", "test", "recall", 2, None, float("nan"), 0, 1),
            ("b", "train", "recall", 2, None, 0.75, 1, 1),
            ("a", "train", "judged", 2, None, 1.0, 1, 1),
            ("a", "train", "judged", 2, 2, 0.5, 1, 1),
            ("a", "train", "judged", 2, 4, 0.25, 1, 1),
        ],
        columns=[*GROUP_COLUMNS, "mean", "n_eligible", "n_queries"],
    ).astype({"pool_size": "Int64"})

    actual = aggregate_metrics(results)
    pd.testing.assert_frame_equal(
        actual.sort_values(GROUP_COLUMNS).reset_index(drop=True),
        expected.sort_values(GROUP_COLUMNS).reset_index(drop=True),
    )


@pytest.mark.parametrize("problem", ["duplicate", "ineligible-zero"])
def test_aggregation_rejects_invalid_records(results, problem):
    if problem == "duplicate":
        invalid = pd.concat([results, results.iloc[[0]]], ignore_index=True)
        message = "Duplicate per-query"
    else:
        invalid = results.assign(value=results["value"].fillna(0))
        message = "Ineligible metric values must be NaN"

    with pytest.raises(ValueError, match=message):
        aggregate_metrics(invalid)


def test_aggregation_of_retrieval_output_weights_queries_equally():
    queries = pd.DataFrame(
        [(3, 3, "test"), (1, 1, "test"), (2, 2, "test")],
        columns=["query_id", "query_group_id", "split"],
    )
    results = evaluate_retrieval(
        predictions={1: [10], 2: [13], 3: [13]},
        queries=queries,
        qrels={1: {10: 2}, 2: {10: 2, 11: 2, 12: 2}, 3: {13: 0}},
        catalog_ids={10, 11, 12, 13},
        config_id="retriever",
        retrieval_depth=2,
        retrieval_cutoffs=[2],
        ranking_cutoffs=[2],
        pool_sizes=[2],
    )

    actual = aggregate_metrics(results).set_index("metric")
    assert set(actual.index) == {
        "strict_recall", "broad_recall", "strict_r_cap", "broad_r_cap", "judged",
        "ndcg_full", "ndcg_oracle",
    }
    # The recall values are 1 and 0 for the two eligible queries, with one and three
    # relevant products respectively. The third query has no relevant products.
    for metric in ("strict_recall", "broad_recall", "strict_r_cap", "broad_r_cap",
                   "ndcg_full", "ndcg_oracle"):
        assert actual.loc[metric, "mean"] == pytest.approx(0.5)
        assert actual.loc[metric, "n_eligible"] == 2
    assert actual.loc["judged", "mean"] == pytest.approx(1 / 3)
    assert actual.loc["judged", "n_eligible"] == 3
    assert actual["n_queries"].tolist() == [3] * 7
    assert actual.loc["ndcg_oracle", "pool_size"] == 2
    assert pd.isna(actual.loc["strict_recall", "pool_size"])
