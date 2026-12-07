"""Load and validate the saved retrieval inputs for hybrid validation."""

import csv
import json
from dataclasses import dataclass
from itertools import pairwise
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import (
    EXPECTED_SPLIT_SHA256,
    clean_relevance_labels,
    fingerprint,
    load_dataset,
    load_query_splits,
)
from ..evaluation.evaluator import evaluate_retrieval
from ..evaluation.relevance import Qrels, build_qrels
from ..evaluation.validation import validate_metric_results, validate_predictions
from .fusion import Ranking

HYBRID_PAIRS = {
    "H1": ("s3_bm25_f6_v_p5b", "d4_e5_f6"),
    "H2": ("s3_bm25_f6_v_p5b", "d4_e5_f7"),
    "H3": ("s3_bm25_f7_p5b", "d4_e5_f6"),
    "H4": ("s3_bm25_f7_p5b", "d3_e5_f5"),
    "H5": ("s3_bm25_f4_p5b", "d1_minilm_f1"),
}
R5_PAIRS = {
    f"R5-{branch}-{name}": (sparse_id, dense_id)
    for branch, sparse_id in (
        ("free", "s4_f5_v_k1.5_b0.25"),
        ("aware", "s4_f5-c_v_k1.5_b0.25"),
    )
    for name, dense_id in (
        ("d3", "d3_e5_f5"),
        ("b3", "r4_b3_e2"),
        ("b2fp16", "r4_b2_fp16_e2"),
    )
}
SOURCE_DEPTHS = (50, 100, 200, 500)
HYBRID_EVALUATION = {
    "split": "validation",
    "retrieval_depth": 500,
    "retrieval_cutoffs": [10, 20, 50, 100, 200, 500],
    "ranking_cutoffs": [5, 10, 20],
    "pool_sizes": list(SOURCE_DEPTHS),
}
_METRIC_KEYS = ["query_id", "query_group_id", "split", "metric", "k", "pool_size"]


@dataclass
class HybridInputs:
    sources: dict[str, dict[int, Ranking]]
    validation: pd.DataFrame
    qrels: Qrels
    catalog_ids: set[int]
    dataset: dict
    source_runs: dict


def load_hybrid_rankings(
    *, configs_dir: Path, results_dir: Path, data_dir: Path, splits_dir: Path
) -> dict[str, dict[int, Ranking]]:
    """Return all seven source runs keyed by config ID and validation query ID.

    Each ranking preserves the full saved prefix so callers can slice both arrays
    at different source depths without opening the artifacts again.
    """
    return load_hybrid_inputs(
        configs_dir=configs_dir, results_dir=results_dir, data_dir=data_dir, splits_dir=splits_dir
    ).sources


def _validation_labels(path: Path, query_ids: set[int]) -> pd.DataFrame:
    rows = []
    query_keys = {str(query_id) for query_id in query_ids}
    with path.open(encoding="utf-8") as file:
        if next(file).strip().split("\t") != ["id", "query_id", "product_id", "label"]:
            raise ValueError("Invalid judgments header.")
        for line in file:
            _, query_id, tail = line.split("\t", 2)
            if query_id in query_keys:
                product_id, label = tail.rstrip("\r\n").split("\t")
                rows.append((int(query_id), int(product_id), label))
    return clean_relevance_labels(pd.DataFrame(rows, columns=["query_id", "product_id", "label"]))


def load_hybrid_inputs(
    *,
    configs_dir: Path,
    results_dir: Path,
    data_dir: Path,
    splits_dir: Path,
    pairs: dict[str, tuple[str, str]] | None = None,
    sparse_results_dir: Path | None = None,
) -> HybridInputs:
    """Load validated source rankings together with evaluation inputs and provenance."""
    fingerprints = {
        path.name: fingerprint(path) for path in (
            data_dir / "product.csv",
            data_dir / "query.csv",
            data_dir / "label.csv",
            splits_dir / "query_splits.csv",
            splits_dir / "split_config.json",
        )
    }
    if pairs is None:
        products, queries, labels = load_dataset(data_dir, splits_dir)
        validation = queries.loc[queries["split"].eq("validation")]
        validation_labels = labels.loc[labels["query_id"].isin(validation["query_id"])]
        pairs = HYBRID_PAIRS
    else:
        if fingerprints["query_splits.csv"] != EXPECTED_SPLIT_SHA256:
            raise ValueError("Frozen split assignment fingerprint mismatch.")
        products = pd.read_csv(data_dir / "product.csv", sep="\t", usecols=["product_id"])
        queries = load_query_splits(splits_dir)
        validation = queries.loc[queries["split"].eq("validation")]
        validation_labels = _validation_labels(data_dir / "label.csv", set(validation["query_id"]))
        if (len(products), len(validation), validation["query_group_id"].nunique()) != (42994, 96, 95):
            raise ValueError("Unexpected frozen validation or catalog size.")

    query_ids = set(validation["query_id"])
    catalog_ids = set(products["product_id"])
    judged_qrels = build_qrels(validation_labels)
    qrels = {query_id: judged_qrels.get(query_id, {}) for query_id in query_ids}
    expected_dataset = {
        "n_products": len(products),
        "n_queries": len(queries),
        "evaluation_split": "validation",
        "n_evaluation_queries": len(validation),
        "n_evaluation_judgments": len(validation_labels),
        "fingerprints": fingerprints,
    }
    if pairs is HYBRID_PAIRS:
        expected_dataset["n_clean_judgments"] = len(labels)
    elif not set(validation_labels["product_id"]) <= catalog_ids:
        raise ValueError("Validation judgments contain IDs outside the frozen catalog.")

    depth = HYBRID_EVALUATION["retrieval_depth"]
    # Retrieval eligibility depends only on the validation judgments, even for empty lists.
    expected_metrics = evaluate_retrieval(
        {query_id: [] for query_id in query_ids},
        validation,
        qrels,
        catalog_ids,
        config_id="hybrid_source",
        retrieval_depth=depth,
        retrieval_cutoffs=HYBRID_EVALUATION["retrieval_cutoffs"],
        ranking_cutoffs=HYBRID_EVALUATION["ranking_cutoffs"],
        pool_sizes=HYBRID_EVALUATION["pool_sizes"],
    )
    expected_eligibility = expected_metrics.set_index(_METRIC_KEYS)["eligible"].sort_index()

    sources = {}
    source_runs = {}
    for column, family in enumerate(("sparse", "dense")):
        config_ids = dict.fromkeys(pair[column] for pair in pairs.values())
        source_root = (sparse_results_dir or results_dir / family) if family == "sparse" else results_dir / family
        for config_id in config_ids:
            run = source_root / config_id
            try:
                config = json.loads((run / "config.json").read_text(encoding="utf-8"))
                canonical = json.loads(
                    (configs_dir / family / f"{config_id}.json").read_text(encoding="utf-8")
                )
                method = "bm25" if family == "sparse" else "dense"
                if (
                    config != canonical
                    or config["config_id"] != config_id
                    or config["method"] != method
                    or config.get("query_representation", {"method": "original"})
                    != {"method": "original"}
                    or config["evaluation"] != HYBRID_EVALUATION
                ):
                    raise ValueError(
                        "Source configuration differs from the protocol or repository."
                    )

                dataset = json.loads((run / "dataset.json").read_text(encoding="utf-8"))
                for key, expected in expected_dataset.items():
                    if dataset[key] != expected:
                        raise ValueError(f"Dataset metadata mismatch for {key}.")
                if dataset["index"]["n_docs"] != len(catalog_ids):
                    raise ValueError("Index catalog count mismatch.")

                metrics = pd.read_csv(
                    run / "query_metrics.csv",
                    dtype={
                        "query_id": "int64",
                        "query_group_id": "int64",
                        "k": "int64",
                        "pool_size": "Int64",
                    },
                )
                validate_metric_results(metrics)
                eligibility = metrics.set_index(_METRIC_KEYS)["eligible"].sort_index()
                if not metrics["config_id"].eq(config_id).all() or not eligibility.equals(
                    expected_eligibility
                ):
                    raise ValueError("Per-query metric coverage, metadata or eligibility mismatch.")

                rankings = _read_rankings(run / "predictions.csv", query_ids, catalog_ids, method)
                lengths = np.array([len(ids) for ids, _ in rankings.values()])
                summary = json.loads((run / "retrieval_summary.json").read_text(encoding="utf-8"))
                if any(
                    summary[key] != expected
                    for key, expected in {
                        "n_queries": len(lengths),
                        "n_empty_results": int((lengths == 0).sum()),
                        "min_candidates": int(lengths.min()),
                        "max_candidates": int(lengths.max()),
                        "mean_candidates": float(lengths.mean()),
                        "median_candidates": float(np.median(lengths)),
                        "n_queries_below_k": {
                            str(k): int((lengths < k).sum())
                            for k in HYBRID_EVALUATION["retrieval_cutoffs"]
                        },
                    }.items()
                ):
                    raise ValueError("Prediction depths disagree with retrieval summary.")
                sources[config_id] = rankings
                source_runs[config_id] = {"directory": str(run.resolve()), "config": config}
            except (OSError, ValueError, TypeError, KeyError, OverflowError, csv.Error) as exc:
                raise ValueError(f"{run}: {exc}") from exc
    return HybridInputs(sources, validation, qrels, catalog_ids, expected_dataset, source_runs)


def _read_rankings(
    path: Path, query_ids: set[int], catalog_ids: set[int], method: str
) -> dict[int, Ranking]:
    product_ids: dict[int, list[int]] = {query_id: [] for query_id in query_ids}
    scores: dict[int, list[float]] = {query_id: [] for query_id in query_ids}
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["query_id", "product_id", "rank", "score"]:
            raise ValueError("Invalid prediction CSV header.")
        for line, row in enumerate(reader, start=2):
            try:
                query, product, rank, score = row
                query_id, product_id, position = int(query), int(product), int(rank)
                value = float(score)
            except ValueError as exc:
                raise ValueError(f"Invalid prediction row {line}: {row!r}.") from exc
            if query_id not in product_ids:
                raise ValueError(f"Prediction row {line}: unexpected query ID {query_id}.")
            if position != len(product_ids[query_id]) + 1:
                raise ValueError(
                    f"Query {query_id}: prediction ranks must be contiguous and ordered."
                )
            if not isfinite(value) or (method == "bm25" and value <= 0):
                raise ValueError(f"Query {query_id}: invalid {method} prediction score.")
            product_ids[query_id].append(product_id)
            scores[query_id].append(value)

    depth = HYBRID_EVALUATION["retrieval_depth"]
    validate_predictions(product_ids, query_ids, catalog_ids, depth)
    for query_id, ids in product_ids.items():
        if method == "dense" and len(ids) != depth:
            raise ValueError(f"Query {query_id}: expected exactly {depth} dense predictions.")
        if any(
            left > right
            for left, right in pairwise(zip((-score for score in scores[query_id]), ids))
        ):
            raise ValueError(f"Query {query_id}: predictions violate score or product ID order.")

    return {
        query_id: (np.array(ids, dtype=np.int64), np.array(scores[query_id], dtype=np.float64))
        for query_id, ids in product_ids.items()
    }
