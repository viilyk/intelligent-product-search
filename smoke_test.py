import math
import pandas as pd

from intelligent_product_search.evaluation.aggregation import (
    aggregate_metrics,
)

import pandas as pd

from intelligent_product_search.evaluation.evaluator import (
    evaluate_retrieval,
    evaluate_ranking,
)

queries = pd.DataFrame({
    "query_id": [1, 2, 3],
    "query_group_id": [1, 2, 3],
    "split": ["validation"] * 3,
})

catalog_ids = {10, 20, 30, 40, 50, 99}

qrels = {
    1: {10: 2, 20: 2, 30: 1, 40: 0},
    2: {40: 1, 50: 0},
    3: {10: 0, 20: 0},
}

predictions = {
    1: [10, 99, 30, 40],
    2: [50, 40],
    3: [],
}

retrieval_results = evaluate_retrieval(
    predictions=predictions,
    queries=queries,
    qrels=qrels,
    catalog_ids=catalog_ids,
    config_id="bm25_smoke",
    retrieval_depth=10,
    retrieval_cutoffs=[2, 5, 10],
    ranking_cutoffs=[1, 2],
    pool_sizes=[2, 5, 10],
)

print(retrieval_results.head(10))
print(retrieval_results.dtypes)

reranked = {
    1: [10, 30],
    2: [40, 50],
    3: [],
}

ranking_results = evaluate_ranking(
    predictions=reranked,
    candidate_pools=predictions,
    queries=queries,
    qrels=qrels,
    catalog_ids=catalog_ids,
    config_id="reranker_smoke",
    pool_size=10,
    ranking_depth=2,
    ranking_cutoffs=[1, 2],
)

print(ranking_results.to_string(index=False))

results = pd.DataFrame({
    "config_id": ["bm25_smoke"] * 4,
    "split": ["validation"] * 4,
    "query_id": [1, 2, 3, 4],
    "query_group_id": [1, 1, 3, 4],
    "metric": ["strict_recall"] * 4,
    "k": [50] * 4,
    "pool_size": pd.array([None] * 4, dtype="Int64"),
    "value": [0.8, 0.4, math.nan, 0.0],
    "eligible": [True, True, False, True],
})

aggregated = aggregate_metrics(results)

print(aggregated.to_string(index=False))

assert len(aggregated) == 1
assert math.isclose(aggregated["mean"].item(), 0.4)
assert aggregated["n_eligible"].item() == 3
assert aggregated["n_queries"].item() == 4
assert aggregated["pool_size"].isna().all()

print("Macro aggregation passed.")

undefined = results.assign(
    value=math.nan,
    eligible=False,
)

aggregated = aggregate_metrics(undefined)

assert len(aggregated) == 1
assert math.isnan(aggregated["mean"].item())
assert aggregated["n_eligible"].item() == 0
assert aggregated["n_queries"].item() == 4

print("Undefined aggregation passed.")

retrieval_summary = aggregate_metrics(retrieval_results)
ranking_summary = aggregate_metrics(ranking_results)

assert len(retrieval_summary) == 23
assert len(ranking_summary) == 8

assert retrieval_summary["n_queries"].eq(3).all()
assert ranking_summary["n_queries"].eq(3).all()

print(retrieval_summary.to_string(index=False))
print(ranking_summary.to_string(index=False))