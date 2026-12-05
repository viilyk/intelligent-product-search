import csv
import json

import numpy as np
import pandas as pd
import pytest

from intelligent_product_search.evaluation.evaluator import evaluate_retrieval
from intelligent_product_search.retrieval import hybrid_artifacts

SPARSE_IDS = ("s3_bm25_f6_v_p5b", "s3_bm25_f7_p5b", "s3_bm25_f4_p5b")
DENSE_IDS = ("d4_e5_f6", "d4_e5_f7", "d3_e5_f5", "d1_minilm_f1")


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    products = pd.DataFrame({"product_id": range(1, 502)})
    queries = pd.DataFrame(
        {
            "query_id": [10, 20],
            "query_group_id": [3, 5],
            "split": ["validation"] * 2,
        }
    )
    labels = pd.DataFrame(
        {
            "query_id": [10, 20],
            "product_id": [9, 1],
            "label": ["Exact", "Partial"],
        }
    )
    monkeypatch.setattr(hybrid_artifacts, "load_dataset", lambda *_: (products, queries, labels))
    paths = {f"{name}_dir": tmp_path / name for name in ("configs", "results", "data", "splits")}
    for name in ("data", "splits"):
        paths[f"{name}_dir"].mkdir()
    fingerprints = {}
    for folder, filenames in (
        ("data", ("product.csv", "query.csv", "label.csv")),
        ("splits", ("query_splits.csv", "split_config.json")),
    ):
        for filename in filenames:
            path = paths[f"{folder}_dir"] / filename
            path.write_text(filename, encoding="utf-8")
            fingerprints[filename] = hybrid_artifacts.fingerprint(path)

    evaluation = {
        "split": "validation",
        "retrieval_depth": 500,
        "retrieval_cutoffs": [10, 20, 50, 100, 200, 500],
        "ranking_cutoffs": [5, 10, 20],
        "pool_sizes": [50, 100, 200, 500],
    }
    dataset = {
        "n_products": 501,
        "n_queries": 2,
        "n_clean_judgments": 2,
        "evaluation_split": "validation",
        "n_evaluation_queries": 2,
        "n_evaluation_judgments": 2,
        "fingerprints": fingerprints,
        "index": {"n_docs": 501},
    }
    for family, ids in (("sparse", SPARSE_IDS), ("dense", DENSE_IDS)):
        config_dir = paths["configs_dir"] / family
        config_dir.mkdir(parents=True)
        for config_id in ids:
            sparse = family == "sparse"
            run = paths["results_dir"] / family / config_id
            run.mkdir(parents=True)
            config = {
                "config_id": config_id,
                "method": "bm25" if sparse else "dense",
                "evaluation": evaluation,
            }
            write_json(config_dir / f"{config_id}.json", config)
            write_json(run / "config.json", config)
            write_json(run / "dataset.json", dataset)
            rows = (
                [(10, 9, 1, 1.2345678901234567), (10, 1, 2, 0.125)]
                if sparse
                else [
                    (query, rank, rank, 1 - rank / 250)
                    for query in (10, 20)
                    for rank in range(1, 501)
                ]
            )
            with (run / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["query_id", "product_id", "rank", "score"])
                writer.writerows(rows)
            predictions = {q: [p for query, p, _, _ in rows if query == q] for q in (10, 20)}
            metrics = evaluate_retrieval(
                predictions,
                queries,
                {10: {9: 2}, 20: {1: 1}},
                set(products["product_id"]),
                config_id,
                500,
                evaluation["retrieval_cutoffs"],
                evaluation["ranking_cutoffs"],
                evaluation["pool_sizes"],
            )
            metrics.to_csv(run / "query_metrics.csv", index=False)
            write_json(
                run / "retrieval_summary.json",
                {
                    "n_queries": 2,
                    "n_empty_results": int(sparse),
                    "min_candidates": 0 if sparse else 500,
                    "max_candidates": 2 if sparse else 500,
                    "mean_candidates": 1 if sparse else 500,
                    "median_candidates": 1 if sparse else 500,
                    "n_queries_below_k": {
                        str(k): 2 if sparse else 0 for k in evaluation["retrieval_cutoffs"]
                    },
                },
            )
    return paths


def test_loads_all_sources_once_and_preserves_saved_prefixes(artifacts, monkeypatch):
    original = hybrid_artifacts._read_rankings
    reads = []

    def read(path, *args):
        reads.append(path)
        return original(path, *args)

    monkeypatch.setattr(hybrid_artifacts, "_read_rankings", read)
    sources = hybrid_artifacts.load_hybrid_rankings(**artifacts)

    assert set(sources) == {*SPARSE_IDS, *DENSE_IDS}
    assert len(reads) == len(set(reads)) == 7
    for run in sources.values():
        assert run.keys() == {10, 20}
        for ids, scores in run.values():
            assert ids.shape == scores.shape
            assert ids.dtype == np.int64
            assert scores.dtype == np.float64
    for config_id in SPARSE_IDS:
        ids, scores = sources[config_id][10]
        np.testing.assert_array_equal(ids, [9, 1])
        np.testing.assert_array_equal(scores, [1.2345678901234567, 0.125])
        assert sources[config_id][20][0].size == 0
    for config_id in DENSE_IDS:
        ids, scores = sources[config_id][20]
        for depth in (50, 100, 200, 500):
            np.testing.assert_array_equal(ids[:depth], np.arange(1, depth + 1))
            assert scores[depth - 1] == 1 - depth / 250


@pytest.mark.parametrize(
    "rows,message",
    [
        ("10,9,1,1\n10,9,2,0.5\n", "duplicate product IDs"),
        ("10,502,1,1\n", "unknown product IDs"),
        ("11,9,1,1\n", "unexpected query ID"),
        ("10,9,0,1\n", "contiguous"),
        ("10,9,2,0.5\n10,1,1,1\n", "contiguous"),
        ("10,9,1,1\n10,1,2,2\n", "score or product ID order"),
        ("10,9,1,1\n10,1,2,1\n", "score or product ID order"),
        ("10,9,1,nan\n", "invalid bm25 prediction score"),
        ("10,9,1,0\n", "invalid bm25 prediction score"),
        ("10,9,1\n", "Invalid prediction row"),
        ("10,9,1,1\n", "retrieval summary"),
    ],
)
def test_rejects_malformed_sparse_predictions(artifacts, rows, message):
    path = artifacts["results_dir"] / "sparse" / SPARSE_IDS[0] / "predictions.csv"
    path.write_text("query_id,product_id,rank,score\n" + rows, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        hybrid_artifacts.load_hybrid_rankings(**artifacts)


def test_rejects_short_dense_rankings(artifacts):
    path = artifacts["results_dir"] / "dense" / DENSE_IDS[0] / "predictions.csv"
    rows = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected exactly 500 dense predictions"):
        hybrid_artifacts.load_hybrid_rankings(**artifacts)


def test_rejects_rankings_beyond_requested_depth(artifacts):
    path = artifacts["results_dir"] / "dense" / DENSE_IDS[0] / "predictions.csv"
    with path.open("a", encoding="utf-8") as file:
        file.write("20,501,501,-1\n")

    with pytest.raises(ValueError, match="maximum depth exceeded"):
        hybrid_artifacts.load_hybrid_rankings(**artifacts)


@pytest.mark.parametrize("both_snapshots", [False, True])
def test_rejects_wrong_requested_depth(artifacts, both_snapshots):
    config_id = SPARSE_IDS[0]
    saved = artifacts["results_dir"] / "sparse" / config_id / "config.json"
    config = json.loads(saved.read_text(encoding="utf-8"))
    config["evaluation"]["retrieval_depth"] = 200
    write_json(saved, config)
    if both_snapshots:
        write_json(artifacts["configs_dir"] / "sparse" / f"{config_id}.json", config)

    with pytest.raises(ValueError, match="Source configuration"):
        hybrid_artifacts.load_hybrid_rankings(**artifacts)


@pytest.mark.parametrize("filename", ["product.csv", "query_splits.csv", "split_config.json"])
def test_rejects_fingerprint_mismatches(artifacts, filename):
    path = artifacts["results_dir"] / "sparse" / SPARSE_IDS[0] / "dataset.json"
    dataset = json.loads(path.read_text(encoding="utf-8"))
    dataset["fingerprints"][filename] = "stale"
    write_json(path, dataset)

    with pytest.raises(ValueError, match="fingerprints"):
        hybrid_artifacts.load_hybrid_rankings(**artifacts)


@pytest.mark.parametrize("mismatch", ["missing query", "query group", "eligibility"])
def test_rejects_incompatible_query_metrics(artifacts, mismatch):
    path = artifacts["results_dir"] / "sparse" / SPARSE_IDS[0] / "query_metrics.csv"
    metrics = pd.read_csv(path)
    if mismatch == "missing query":
        metrics = metrics.loc[metrics["query_id"].eq(10)]
    elif mismatch == "query group":
        metrics.loc[metrics["query_id"].eq(10), "query_group_id"] = 99
    else:
        metrics.loc[0, ["eligible", "value"]] = [False, np.nan]
    metrics.to_csv(path, index=False)

    with pytest.raises(ValueError, match="metric coverage, metadata or eligibility"):
        hybrid_artifacts.load_hybrid_rankings(**artifacts)
