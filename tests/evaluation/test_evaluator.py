from math import log2

import pandas as pd
import pytest

from intelligent_product_search.evaluation.evaluator import evaluate_ranking, evaluate_retrieval

METADATA = [(1, 1, "validation"), (2, 1, "validation"), (3, 3, "test")]
RESULT_COLUMNS = [
    "config_id", "query_id", "query_group_id", "split", "metric", "k", "pool_size",
    "value", "eligible",
]
DISCOUNT = 1 / log2(3)


@pytest.fixture
def retrieval():
    return dict(
        predictions={3: [13], 2: [], 1: [99, 11, 10]},
        queries=pd.DataFrame(METADATA[::-1], columns=["query_id", "query_group_id", "split"]),
        qrels={1: {10: 2, 11: 1, 12: 2}, 2: {11: 1}, 3: {13: 0}},
        catalog_ids={10, 11, 12, 13, 99},
        config_id="retriever",
        retrieval_depth=5,
        retrieval_cutoffs=[1, 2],
        ranking_cutoffs=[1, 2],
        pool_sizes=[2, 3, 5],
    )


@pytest.fixture
def ranking(retrieval):
    return dict(
        predictions={3: [13], 1: [99, 11], 2: []},
        candidate_pools=retrieval["predictions"],
        queries=retrieval["queries"],
        qrels=retrieval["qrels"],
        catalog_ids=retrieval["catalog_ids"],
        config_id="reranker",
        pool_size=5,
        ranking_depth=2,
        ranking_cutoffs=[1, 2],
    )


def assert_records(actual, config_id, rows):
    metadata = {query: (group, split) for query, group, split in METADATA}
    expected = pd.DataFrame(
        [(config_id, query, *metadata[query], metric, k, pool, value, value is not None)
         for query, metric, k, pool, value in rows],
        columns=RESULT_COLUMNS,
    ).astype({"pool_size": "Int64", "value": "float64"})
    keys = ["query_id", "metric", "k", "pool_size"]
    pd.testing.assert_frame_equal(
        actual.sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_exact=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert actual["query_id"].tolist() == sorted(actual["query_id"])


def test_retrieval_metrics_metadata_and_complete_eligibility(retrieval):
    binary_metrics = ["strict_recall", "broad_recall", "strict_r_cap", "broad_r_cap", "judged"]
    rows = []
    for query, k, values in [
        (1, 1, [0, 0, 0, 0, 0]),
        (1, 2, [0, 1 / 3, 0, 1 / 2, 1 / 2]),
        (2, 1, [None, 0, None, 0, 0]),
        (2, 2, [None, 0, None, 0, 0]),
        (3, 1, [None, None, None, None, 1]),
        (3, 2, [None, None, None, None, 1 / 2]),
    ]:
        rows.extend(
            (query, metric, k, None, value) for metric, value in zip(binary_metrics, values)
        )

    full_ideal_at_two = 3 + 3 * DISCOUNT
    for query, k, full, oracles in [
        (1, 1, 0, [1 / 3, 1, 1]),
        (1, 2, DISCOUNT / full_ideal_at_two,
         [1 / full_ideal_at_two, (3 + DISCOUNT) / full_ideal_at_two,
          (3 + DISCOUNT) / full_ideal_at_two]),
        (2, 1, 0, [0, 0, 0]),
        (2, 2, 0, [0, 0, 0]),
        (3, 1, None, [None, None, None]),
        (3, 2, None, [None, None, None]),
    ]:
        rows.append((query, "ndcg_full", k, None, full))
        rows.extend((query, "ndcg_oracle", k, pool, value)
                    for pool, value in zip([2, 3, 5], oracles))

    assert_records(evaluate_retrieval(**retrieval), "retriever", rows)


def test_ranking_metrics_use_full_judgments_and_complete_candidate_pool(ranking):
    metrics = ["ndcg_full", "ndcg_pool", "ndcg_oracle", "judged"]
    rows = []
    full_ideal = 3 + 3 * DISCOUNT
    pool_ideal = 3 + DISCOUNT
    for query, k, values in [
        (1, 1, [0, 0, 1, 0]),
        (1, 2, [DISCOUNT / full_ideal, DISCOUNT / pool_ideal, pool_ideal / full_ideal, 1 / 2]),
        (2, 1, [0, None, 0, 0]),
        (2, 2, [0, None, 0, 0]),
        (3, 1, [None, None, None, 1]),
        (3, 2, [None, None, None, 1 / 2]),
    ]:
        rows.extend((query, metric, k, 5, value) for metric, value in zip(metrics, values))

    assert_records(evaluate_ranking(**ranking), "reranker", rows)


def test_nonempty_pool_with_only_zero_gain_products(ranking):
    ranking["qrels"][2] = {11: 1, 13: 0}
    ranking["candidate_pools"][2] = [99, 13]
    ranking["predictions"][2] = [13, 99]
    results = evaluate_ranking(**ranking)
    query = results.loc[results["query_id"].eq(2) & results["k"].eq(2)].set_index("metric")

    assert query["eligible"].to_dict() == {
        "ndcg_full": True, "ndcg_pool": False, "ndcg_oracle": True, "judged": True,
    }
    assert query.loc["ndcg_full", "value"] == query.loc["ndcg_oracle", "value"] == 0
    assert pd.isna(query.loc["ndcg_pool", "value"])
    assert query.loc["judged", "value"] == 0.5


def test_oracle_is_nondecreasing_for_nested_retrieval_prefixes(retrieval):
    results = evaluate_retrieval(**retrieval)
    eligible = results.loc[results["metric"].eq("ndcg_oracle") & results["eligible"]]
    for _, group in eligible.groupby(["query_id", "k"]):
        scores = group.sort_values("pool_size")["value"].tolist()
        assert scores == sorted(scores)


@pytest.mark.parametrize("reranked", [[99, 11], [10, 11], [11, 10], [10, 99]])
def test_per_query_ndcg_identity_and_oracle_upper_bound(ranking, reranked):
    ranking["predictions"][1] = reranked
    rows = evaluate_ranking(**ranking)
    values = rows.pivot(index=["query_id", "k"], columns="metric", values="value")
    eligible = values.dropna(subset=["ndcg_full", "ndcg_pool", "ndcg_oracle"])
    assert len(eligible) == 2

    for row in eligible.itertuples():
        assert row.ndcg_full == pytest.approx(row.ndcg_pool * row.ndcg_oracle)
        assert row.ndcg_full <= row.ndcg_oracle + 1e-12


@pytest.mark.parametrize("mode", ["retrieval", "ranking"])
def test_evaluator_order_is_independent_of_query_input_order(mode, retrieval, ranking):
    evaluator, params = (
        (evaluate_retrieval, retrieval) if mode == "retrieval" else (evaluate_ranking, ranking)
    )
    reordered = params | {
        "queries": params["queries"].iloc[::-1],
        "predictions": dict(reversed(list(params["predictions"].items()))),
    }

    pd.testing.assert_frame_equal(evaluator(**params), evaluator(**reordered))


@pytest.mark.parametrize("mode", ["retrieval", "ranking"])
def test_evaluator_rejects_missing_qrels(mode, retrieval, ranking):
    evaluator, params = (
        (evaluate_retrieval, retrieval) if mode == "retrieval" else (evaluate_ranking, ranking)
    )
    qrels = {query: grades for query, grades in params["qrels"].items() if query != 2}

    with pytest.raises(ValueError, match="Missing qrels for 1"):
        evaluator(**(params | {"qrels": qrels}))


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"predictions": {1: [10], 2: []}}, "missing"),
        ({"predictions": {1: [10, 10], 2: [], 3: []}}, "duplicate product IDs"),
        ({"retrieval_cutoffs": [6]}, "Retrieval cutoff exceeds retrieval depth"),
        ({"pool_sizes": [1, 5]}, "Ranking cutoff exceeds the smallest pool size"),
    ],
)
def test_retrieval_rejects_invalid_input(retrieval, changes, message):
    with pytest.raises(ValueError, match=message):
        evaluate_retrieval(**(retrieval | changes))


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"pool_size": 2}, "maximum depth exceeded"),
        ({"ranking_depth": 6}, "Ranking depth exceeds pool size"),
        ({"predictions": {1: [12, 11], 2: [], 3: [13]}}, "outside candidate pool"),
        ({"predictions": {1: [11], 2: [], 3: [13]}}, "expected 2 ranked products"),
    ],
)
def test_ranking_rejects_invalid_input(ranking, changes, message):
    with pytest.raises(ValueError, match=message):
        evaluate_ranking(**(ranking | changes))


def test_retrieval_judged_uses_both_cutoff_sets_once(retrieval):
    retrieval["retrieval_cutoffs"] = [2, 4]
    retrieval["ranking_cutoffs"] = [2, 3]
    retrieval["pool_sizes"] = [3, 5]
    retrieval["qrels"][3] = {}

    results = evaluate_retrieval(**retrieval)
    judged = results.loc[results["metric"].eq("judged"), ["query_id", "k", "value"]]
    # Query 2 has no results. Query 3 has a result but no judgments.
    expected = [
        (1, 2, 1 / 2), (1, 3, 2 / 3), (1, 4, 2 / 4),
        (2, 2, 0), (2, 3, 0), (2, 4, 0),
        (3, 2, 0), (3, 3, 0), (3, 4, 0),
    ]
    assert sorted(judged.itertuples(index=False, name=None)) == expected
    assert results.loc[results["metric"].eq("judged"), "eligible"].all()
    assert not results.duplicated(["query_id", "metric", "k", "pool_size"]).any()

    recall = results["metric"].isin(
        ["strict_recall", "broad_recall", "strict_r_cap", "broad_r_cap"]
    )
    assert set(results.loc[recall, "k"]) == {2, 4}
    assert set(results.loc[results["metric"].str.startswith("ndcg_"), "k"]) == {2, 3}
    without_qrels = results.loc[results["query_id"].eq(3) & results["metric"].ne("judged")]
    assert not without_qrels["eligible"].any()
    assert without_qrels["value"].isna().all()
