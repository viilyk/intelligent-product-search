import math
from collections.abc import Sequence, Set

import pandas as pd

from .relevance import (
    QueryQrels,
    Qrels,
    get_relevant_ids,
    get_evaluation_grades
)

from .metrics import (
    recall_at_k,
    capped_recall_at_k,
    judged_at_k,
    dcg_at_k,
    idcg_at_k,
    normalized_dcg,
)

from .validation import (
    Predictions,
    validate_predictions,
    validate_reranking,
    validate_retrieval_parameters,
    validate_ranking_parameters,
)


def _metric_record(
    query_id: int,
    metric: str,
    k: int,
    value: float,
    eligible: bool,
    pool_size: int | None = None,
) -> dict:
    
    if eligible and not math.isfinite(value):
        raise ValueError("Eligible metric must be finite.")

    if not eligible and not math.isnan(value):
        raise ValueError("Ineligible metric must be NaN.")

    return {
        "query_id": query_id,
        "metric": metric,
        "k": k,
        "pool_size": pool_size,
        "value": value,
        "eligible": eligible,
    }


def _evaluate_retrieval_query(
    query_id: int,
    ranked_ids: Sequence[int],
    query_qrels: QueryQrels,
    retrieval_cutoffs: Sequence[int],
    ranking_cutoffs: Sequence[int],
    pool_sizes: Sequence[int],
) -> list[dict]:
    """Evaluate retrieval metrics for a single query."""

    strict_ids = get_relevant_ids(
        query_qrels, min_grade=2
    )
    broad_ids = get_relevant_ids(
        query_qrels, min_grade=1
    )

    strict_eligible = bool(strict_ids)
    broad_eligible = bool(broad_ids)

    records = []

    for k in retrieval_cutoffs:
        values = {
            "strict_recall": (
                recall_at_k(ranked_ids, strict_ids, k),
                strict_eligible,
            ),
            "broad_recall": (
                recall_at_k(ranked_ids, broad_ids, k),
                broad_eligible,
            ),
            "strict_r_cap": (
                capped_recall_at_k(ranked_ids, strict_ids, k),
                strict_eligible,
            ),
            "broad_r_cap": (
                capped_recall_at_k(ranked_ids, broad_ids, k),
                broad_eligible,
            ),
        }

        for metric, (value, eligible) in values.items():
            records.append(
                _metric_record(query_id, metric, k, value, eligible)
            )

    judged_cutoffs = sorted(
        set(retrieval_cutoffs) | set(ranking_cutoffs)
    )

    for k in judged_cutoffs:
        records.append(
            _metric_record(
                query_id=query_id,
                metric="judged",
                k=k,
                value=judged_at_k(ranked_ids, query_qrels, k),
                eligible=True,
            )
        )

    ranked_grades = get_evaluation_grades(
        ranked_ids, query_qrels
    )

    full_grades = sorted(
        query_qrels.values(), reverse=True
    )

    full_eligible = any(grade > 0 for grade in full_grades)

    full_idcgs = {
        k: dcg_at_k(full_grades, k)
        for k in ranking_cutoffs
    }

    for k in ranking_cutoffs:
        dcg_model = dcg_at_k(ranked_grades, k)

        records.append(
            _metric_record(
                query_id=query_id,
                metric="ndcg_full",
                k=k,
                value=normalized_dcg(
                    dcg_model, full_idcgs[k]
                ),
                eligible=full_eligible,
            )
        )

    for pool_size in pool_sizes:
        pool_grades = sorted(
            ranked_grades[:pool_size],
            reverse=True,
        )

        for k in ranking_cutoffs:
            idcg_pool = dcg_at_k(pool_grades, k)

            records.append(
                _metric_record(
                    query_id=query_id,
                    metric="ndcg_oracle",
                    k=k,
                    value=normalized_dcg(
                        idcg_pool, full_idcgs[k]
                    ),
                    eligible=full_eligible,
                    pool_size=pool_size,
                )
            )

    return records


def _evaluate_ranking_query(
    query_id: int,
    ranked_ids: Sequence[int],
    candidate_ids: Sequence[int],
    query_qrels: QueryQrels,
    ranking_cutoffs: Sequence[int],
    pool_size: int,
) -> list[dict]:
    """Evaluate ranking metrics for a single query."""

    ranked_grades = get_evaluation_grades(
        ranked_ids, query_qrels
    )

    full_grades = sorted(
        query_qrels.values(), reverse=True
    )

    pool_grades = sorted(
        get_evaluation_grades(candidate_ids, query_qrels),
        reverse=True,
    )

    full_eligible = any(grade > 0 for grade in full_grades)
    pool_eligible = any(grade > 0 for grade in pool_grades)

    records = []

    for k in ranking_cutoffs:
        dcg_model = dcg_at_k(ranked_grades, k)
        idcg_full = dcg_at_k(full_grades, k)
        idcg_pool = dcg_at_k(pool_grades, k)

        values = {
            "ndcg_full": (
                normalized_dcg(dcg_model, idcg_full),
                full_eligible,
            ),
            "ndcg_pool": (
                normalized_dcg(dcg_model, idcg_pool),
                pool_eligible,
            ),
            "ndcg_oracle": (
                normalized_dcg(idcg_pool, idcg_full),
                full_eligible,
            ),
            "judged": (
                judged_at_k(ranked_ids, query_qrels, k),
                True,
            ),
        }

        for metric, (value, eligible) in values.items():
            records.append(
                _metric_record(
                    query_id=query_id,
                    metric=metric,
                    k=k,
                    value=value,
                    eligible=eligible,
                    pool_size=pool_size,
                )
            )

    return records


def _prepare_query_metadata(
    queries: pd.DataFrame,
) -> pd.DataFrame:
    """Prepare metadata for the evaluated query set."""

    columns = [
        "query_id",
        "query_group_id",
        "split",
    ]

    missing = set(columns) - set(queries.columns)

    if missing:
        raise ValueError(
            f"Missing query columns: {sorted(missing)}."
        )

    metadata = queries[columns].copy()

    if metadata.empty:
        raise ValueError("Query set must not be empty.")

    if metadata.isna().any().any():
        raise ValueError("Missing query metadata.")

    if not metadata["query_id"].is_unique:
        raise ValueError("Duplicate query IDs.")

    if not metadata["split"].isin(
        ["train", "validation", "test"]
    ).all():
        raise ValueError("Unknown split.")

    return metadata.sort_values("query_id")


def _build_results(
    records: list[dict],
    metadata: pd.DataFrame,
    config_id: str,
) -> pd.DataFrame:
    """Build the final per-query evaluation table."""

    results = pd.DataFrame.from_records(records)

    results = results.merge(
        metadata,
        on="query_id",
        how="left",
        validate="many_to_one",
    )

    results["config_id"] = config_id

    results["pool_size"] = results["pool_size"].astype(
        "Int64"
    )

    return results[
        [
            "config_id",
            "query_id",
            "query_group_id",
            "split",
            "metric",
            "k",
            "pool_size",
            "value",
            "eligible",
        ]
    ]


def evaluate_retrieval(
    predictions: Predictions,
    queries: pd.DataFrame,
    qrels: Qrels,
    catalog_ids: Set[int],
    config_id: str,
    retrieval_depth: int,
    retrieval_cutoffs: Sequence[int],
    ranking_cutoffs: Sequence[int],
    pool_sizes: Sequence[int],
) -> pd.DataFrame:
    """Evaluate retrieval predictions."""

    validate_retrieval_parameters(
        retrieval_depth=retrieval_depth,
        retrieval_cutoffs=retrieval_cutoffs,
        ranking_cutoffs=ranking_cutoffs,
        pool_sizes=pool_sizes,
    )

    metadata = _prepare_query_metadata(queries)
    query_ids = set(metadata["query_id"])

    validate_predictions(
        predictions=predictions,
        query_ids=query_ids,
        catalog_ids=catalog_ids,
        max_depth=retrieval_depth,
    )

    missing_qrels = query_ids - qrels.keys()

    if missing_qrels:
        raise ValueError(
            f"Missing qrels for {len(missing_qrels)} queries."
        )

    records = []

    for query_id in metadata["query_id"]:
        records.extend(
            _evaluate_retrieval_query(
                query_id=query_id,
                ranked_ids=predictions[query_id],
                query_qrels=qrels[query_id],
                retrieval_cutoffs=retrieval_cutoffs,
                ranking_cutoffs=ranking_cutoffs,
                pool_sizes=pool_sizes,
            )
        )

    return _build_results(
        records, metadata, config_id
    )


def evaluate_ranking(
    predictions: Predictions,
    candidate_pools: Predictions,
    queries: pd.DataFrame,
    qrels: Qrels,
    catalog_ids: Set[int],
    config_id: str,
    pool_size: int,
    ranking_depth: int,
    ranking_cutoffs: Sequence[int],
) -> pd.DataFrame:
    """Evaluate reranking predictions."""

    validate_ranking_parameters(
        pool_size=pool_size,
        ranking_depth=ranking_depth,
        ranking_cutoffs=ranking_cutoffs,
    )

    metadata = _prepare_query_metadata(queries)
    query_ids = set(metadata["query_id"])

    validate_predictions(
        predictions=candidate_pools,
        query_ids=query_ids,
        catalog_ids=catalog_ids,
        max_depth=pool_size,
    )

    validate_predictions(
        predictions=predictions,
        query_ids=query_ids,
        catalog_ids=catalog_ids,
        max_depth=ranking_depth,
    )

    validate_reranking(
        predictions=predictions,
        candidate_pools=candidate_pools,
        ranking_depth=ranking_depth,
    )

    missing_qrels = query_ids - qrels.keys()

    if missing_qrels:
        raise ValueError(
            f"Missing qrels for {len(missing_qrels)} queries."
        )

    records = []

    for query_id in metadata["query_id"]:
        records.extend(
            _evaluate_ranking_query(
                query_id=query_id,
                ranked_ids=predictions[query_id],
                candidate_ids=candidate_pools[query_id],
                query_qrels=qrels[query_id],
                ranking_cutoffs=ranking_cutoffs,
                pool_size=pool_size,
            )
        )

    return _build_results(
        records, metadata, config_id
    )