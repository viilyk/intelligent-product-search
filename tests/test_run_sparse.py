import hashlib
import json
import sys
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from intelligent_product_search.benchmarking import environment
from intelligent_product_search.preprocessing.representation import REPRESENTATION_FIELDS

ROOT = Path(__file__).resolve().parents[1]
S1_CONFIG = ROOT / "configs/sparse/s1_bm25_baseline.json"


@pytest.fixture
def runner():
    return run_path(str(ROOT / "scripts/run_sparse.py"))["main"].__globals__


@pytest.mark.parametrize(
    "change,message",
    [
        ({"method": "dense"}, "Unsupported retrieval method"),
        ({"representation": {"id": "F8", "fields": ["product_name"]}}, "Unsupported product"),
        ({"preprocessing": {"id": "P2", "stemming": True}}, "stemming must be a mapping"),
        ({"evaluation": {"split": "test"}}, "Only validation"),
        ({"config_id": "../outside"}, "Invalid configuration ID"),
    ],
)
def test_load_config_rejects_unsupported_modes(runner, tmp_path, change, message):
    config = json.loads(S1_CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config | change), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        runner["load_config"](path)


@pytest.mark.parametrize(
    "suffix, rep_id, feature_keys",
    [
        ("f2", "F2", None), ("f3_kv", "F3", True), ("f3_v", "F3", False),
        ("f4", "F4", None), ("f5_kv", "F5", True), ("f5_v", "F5", False),
        ("f6_kv", "F6", True), ("f6_v", "F6", False), ("f7", "F7", None),
    ],
)
def test_s2_configs_preserve_s1_parameters(runner, suffix, rep_id, feature_keys):
    baseline = runner["load_config"](S1_CONFIG)
    path = S1_CONFIG.with_name(f"s2_bm25_{suffix}.json")
    representation = {"id": rep_id, "fields": list(REPRESENTATION_FIELDS[rep_id])}
    if feature_keys is not None:
        representation["include_feature_keys"] = feature_keys
    assert runner["load_config"](path) == baseline | {
        "config_id": path.stem, "experiment_id": "S2", "representation": representation,
    }


@pytest.mark.parametrize(
    "representation, message",
    [
        ({"id": "F2", "fields": ["product_name"]}, "Invalid fields for representation F2"),
        (
            {"id": "F2", "fields": ["product_description", "product_name"]},
            "Invalid fields for representation F2",
        ),
        *(
            (
                {"id": "F3", "fields": list(REPRESENTATION_FIELDS["F3"])} | options,
                "include_feature_keys must be explicitly set",
            )
            for options in (
                {}, {"include_feature_keys": None}, {"include_feature_keys": 1},
                {"include_feature_keys": "false"},
            )
        ),
        (
            {"id": "F2", "fields": list(REPRESENTATION_FIELDS["F2"]), "include_feature_keys": False},
            "Unexpected representation parameters",
        ),
    ],
)
def test_load_config_rejects_inconsistent_representation(runner, tmp_path, representation, message):
    config = json.loads(S1_CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config | {"representation": representation}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        runner["load_config"](path)


@pytest.mark.parametrize("suffix", ["f4", "f7", "f6_v"])
def test_q1_config_changes_only_identifiers_and_query_representation(runner, suffix):
    stem = f"q1_bm25_{suffix}"
    s2_config = S1_CONFIG.with_name(f"s2_bm25_{suffix}.json")
    baseline = runner["load_config"](s2_config)
    assert "query_representation" not in baseline
    assert runner["load_config"](S1_CONFIG.with_name(f"{stem}.json")) == baseline | {
        "config_id": stem,
        "experiment_id": "Q1",
        "query_representation": {"method": "category_expansion"},
    }


@pytest.mark.parametrize(
    "setting, message",
    [
        (None, "Expected a query representation object"),
        (["original"], "Expected a query representation object"),
        ({}, "Unexpected query representation parameters"),
        ({"method": "original", "weight": 1}, "Unexpected query representation parameters"),
        ({"method": "Q1"}, "Unsupported query representation method"),
        ({"method": []}, "Unsupported query representation method"),
    ],
)
def test_load_config_rejects_invalid_query_representation(runner, tmp_path, setting, message):
    config = json.loads(S1_CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config | {"query_representation": setting}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        runner["load_config"](path)


@pytest.mark.parametrize(
    "stem, final_document_length, q2_category, expected_q2_match",
    [
        ("s1_bm25_baseline", 1, None, False),
        ("s2_bm25_f6_kv", 8, None, True),
        ("s2_bm25_f6_v", 7, None, False),
        ("s2_bm25_f7", 6, None, False),
        ("explicit_original", 6, "garden", False),
        ("q1_bm25_f7", 6, "  garden  ", True),
        ("q1_bm25_f7", 6, pd.NA, False),
        ("s3_bm25_f6_v_p2", 7, None, False),
    ],
)
def test_sparse_cli_writes_consistent_artifacts_for_full_catalog(
    runner, monkeypatch, tmp_path, stem, final_document_length, q2_category, expected_q2_match,
):
    config_path = S1_CONFIG.with_name(f"{stem}.json")
    if stem == "explicit_original":
        original = runner["load_config"](S1_CONFIG.with_name("s2_bm25_f7.json"))
        config_path = tmp_path / "explicit_original.json"
        config_path.write_text(json.dumps(original | {
            "query_representation": {"method": "original"},
        }), encoding="utf-8")
    configured = json.loads(config_path.read_text(encoding="utf-8"))
    method = configured.get("query_representation", {}).get("method", "original")
    products = pd.DataFrame({
        "product_id": [20, 10, 30], "product_name": ["oak", "oak", "pine"],
        "product_description": [None, None, "secondhand"],
        "product_features": [None, None, "unmatched: cedar"],
        "product_class": [None, None, "outdoor|utility"],
        "category hierarchy": [None, None, "garden / storage"],
    })
    total_terms = 2 + final_document_length
    queries = pd.DataFrame(
        [(2, 1, "validation", "unmatched"), (3, 3, "train", "pine"), (1, 1, "validation", "oak")],
        columns=["query_id", "query_group_id", "split", "query"],
    )
    if stem in {"explicit_original", "q1_bm25_f7"}:
        queries["query_class"] = [q2_category, None, "  OAK!  "]
    labels = pd.DataFrame(
        [(1, 20, "Exact"), (2, 30, "Partial"), (3, 30, "Exact")],
        columns=["query_id", "product_id", "label"],
    )
    data_dir = tmp_path / "raw"
    splits_dir = tmp_path / "splits"
    output = tmp_path / "out"
    data_dir.mkdir()
    splits_dir.mkdir()
    for name, frame in (("product", products), ("query", queries), ("label", labels)):
        frame.to_csv(data_dir / f"{name}.csv", index=False, sep="\t")
    queries.drop(columns="query").to_csv(splits_dir / "query_splits.csv", index=False)
    (splits_dir / "split_config.json").write_text("{}", encoding="utf-8")

    def load_dataset(*, data_dir, splits_dir):
        assert data_dir == tmp_path / "raw"
        assert splits_dir == tmp_path / "splits"
        return products, queries, labels

    monkeypatch.setitem(runner, "load_dataset", load_dataset)
    monkeypatch.setattr(environment, "_get_git_info", lambda _: {"commit": None, "dirty": None})
    monkeypatch.setattr(sys, "argv", [
        "run_sparse.py", "--config", str(config_path), "--data-dir", str(data_dir),
        "--splits-dir", str(splits_dir), "--output-dir", str(output),
    ])
    build_query_text = runner["build_query_text"]
    construction_calls = []

    def record_construction(query, *, method):
        text = build_query_text(query, method=method)
        construction_calls.append((query["query_id"], method, text))
        return text

    monkeypatch.setitem(runner, "build_query_text", record_construction)
    runner["main"]()

    q1_text = "oak OAK!" if method == "category_expansion" else "oak"
    q2_text = "unmatched garden" if stem == "q1_bm25_f7" and expected_q2_match else "unmatched"
    expected_calls = [(1, method, q1_text), (2, method, q2_text)]
    assert construction_calls[:2] == expected_calls
    assert len(construction_calls[2:]) == 20  # 10 warmups and five measured passes.
    assert set(construction_calls[2:]) == set(expected_calls)

    assert {path.name for path in output.iterdir()} == {
        "config.json", "dataset.json", "environment.json", "predictions.csv",
        "query_metrics.csv", "aggregate_metrics.csv", "retrieval_summary.json",
        "benchmark.json", "latency.csv",
    }

    def read_json(name):
        return json.loads((output / name).read_text(encoding="utf-8"))

    config = read_json("config.json")
    assert config == configured
    dataset = read_json("dataset.json")
    paths = [*data_dir.glob("*.csv"), *splits_dir.iterdir()]
    assert dataset == {
        "n_products": 3, "n_queries": 3, "n_clean_judgments": 3,
        "evaluation_split": "validation", "n_evaluation_queries": 2, "n_evaluation_judgments": 2,
        "index": {
            "n_docs": 3, "vocabulary_size": 1 + final_document_length,
            "avg_doc_length": total_terms / 3, "n_postings": total_terms,
        },
        "fingerprints": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    metadata = read_json("environment.json")
    assert set(metadata) == {"timestamp_utc", "system", "hardware", "software", "threading", "git"}
    assert metadata["git"] == {"commit": None, "dirty": None}

    predictions = pd.read_csv(output / "predictions.csv")
    assert list(predictions) == ["query_id", "product_id", "rank", "score"]
    expected_ranks = [[1, 10, 1], [1, 20, 2]]
    if expected_q2_match:
        expected_ranks.append([2, 30, 1])
    assert predictions.iloc[:, :3].values.tolist() == expected_ranks
    assert np.isfinite(predictions["score"]).all()
    assert predictions["score"].iloc[0] == predictions["score"].iloc[1] > 0

    metrics = pd.read_csv(output / "query_metrics.csv")
    assert list(metrics) == [
        "config_id", "query_id", "query_group_id", "split", "metric", "k",
        "pool_size", "value", "eligible",
    ]
    assert set(metrics["config_id"]) == {config["config_id"]}
    assert set(metrics["split"]) == {"validation"}
    assert metrics.groupby("query_id").size().to_dict() == {1: 46, 2: 46}
    assert set(metrics["query_group_id"]) == {1}
    keys = ["config_id", "split", "metric", "k", "pool_size"]
    assert not metrics.duplicated([*keys, "query_id"]).any()
    assert metrics["eligible"].equals(metrics["value"].notna())

    judged = metrics.loc[metrics["metric"].eq("judged")]
    evaluation = config["evaluation"]
    cutoffs = set(evaluation["retrieval_cutoffs"]) | set(evaluation["ranking_cutoffs"])
    assert len(judged) == 2 * len(cutoffs)
    matched = predictions.merge(labels, on=["query_id", "product_id"])
    judged_counts = matched["query_id"].value_counts()
    for record in judged.itertuples():
        assert record.eligible
        assert record.value == pytest.approx(judged_counts.get(record.query_id, 0) / record.k)
    strict = metrics.loc[metrics["metric"].eq("strict_recall") & metrics["k"].eq(50)]
    assert strict.loc[strict["eligible"], ["query_id", "value"]].values.tolist() == [[1, 1]]
    broad = metrics.loc[metrics["metric"].eq("broad_recall") & metrics["k"].eq(50)]
    assert broad.loc[broad["eligible"], "query_id"].tolist() == [1, 2]

    aggregate = pd.read_csv(output / "aggregate_metrics.csv")
    assert list(aggregate) == [*keys, "mean", "n_eligible", "n_queries"]
    expected = metrics.groupby(keys, dropna=False).agg(
        mean=("value", "mean"), n_eligible=("eligible", "sum"), n_queries=("query_id", "size"),
    ).reset_index()
    pd.testing.assert_frame_equal(aggregate, expected, check_exact=False)

    counts = predictions.groupby("query_id").size().reindex([1, 2], fill_value=0)
    assert read_json("retrieval_summary.json") == {
        "n_queries": len(counts), "n_empty_results": int(counts.eq(0).sum()),
        "min_candidates": counts.min(), "max_candidates": counts.max(),
        "mean_candidates": counts.mean(), "median_candidates": counts.median(),
        "n_queries_below_k": {
            str(k): int(counts.lt(k).sum()) for k in config["evaluation"]["retrieval_cutoffs"]
        },
    }

    latency = pd.read_csv(output / "latency.csv")
    assert list(latency) == ["pass", "query_id", "latency_ms"]
    assert latency[["pass", "query_id"]].values.tolist() == [
        [p, q] for p in range(1, 6) for q in (1, 2)
    ]
    values = latency["latency_ms"]
    assert np.isfinite(values).all() and values.ge(0).all()
    benchmark = read_json("benchmark.json")
    assert set(benchmark) == {"index_build_seconds", "model_init_seconds", "latency", "memory"}
    for key in ("index_build_seconds", "model_init_seconds"):
        assert np.isfinite(benchmark[key]) and benchmark[key] >= 0
    assert benchmark["latency"] == pytest.approx({
        "retrieval_depth": 500, "n_warmup": 10, "n_passes": 5, "seed": 42,
        "n_measurements": len(values), "mean_ms": values.mean(), "p50_ms": values.median(),
        "p95_ms": values.quantile(0.95), "min_ms": values.min(), "max_ms": values.max(),
    })
    memory = benchmark["memory"]
    assert set(memory) == {
        "index_array_bytes", "index_estimated_bytes", "retriever_estimated_bytes",
    }
    assert memory["index_array_bytes"] == 3 * 12 + total_terms * 8
    assert memory["index_array_bytes"] <= memory["index_estimated_bytes"]
    assert memory["index_estimated_bytes"] <= memory["retriever_estimated_bytes"]


@pytest.mark.parametrize(
    "stem", ["s1_bm25_baseline", "s2_bm25_f6_kv", "q1_bm25_f7", "s3_bm25_f6_v_p1a"],
)
def test_sparse_cli_rejects_existing_output_before_running(runner, monkeypatch, tmp_path, stem):
    existing = tmp_path / "existing"
    existing.mkdir()
    marker = existing / "config.json"
    marker.write_bytes(b"existing run")
    path = S1_CONFIG.with_name(f"{stem}.json")
    monkeypatch.setattr(sys, "argv", [
        "run_sparse.py", "--config", str(path), "--output-dir", str(existing),
    ])
    monkeypatch.setitem(runner, "run_experiment", lambda **_: pytest.fail("experiment started"))

    with pytest.raises(FileExistsError, match="Output directory already exists"):
        runner["main"]()

    assert list(existing.iterdir()) == [marker]
    assert marker.read_bytes() == b"existing run"

    

def test_category_with_no_new_p0_terms_preserves_ranks_and_scores(runner):
    tokenizer = runner["build_tokenizer"]({"id": "P0"})
    index = runner["InvertedIndex"].build([3, 1, 4], ["oak", "oak chair", "chair"], tokenizer)
    retriever = runner["BM25"](index=index, tokenizer=tokenizer)
    queries = pd.DataFrame([{"query_id": 7, "query": "Oak chair", "query_class": "CHAIR! OAK"}])
    original, original_rows = runner["run_retrieval"](retriever, queries, 3)
    expanded, expanded_rows = runner["run_retrieval"](
        retriever, queries, 3, query_method="category_expansion",
    )
    assert original == expanded
    assert len(original_rows) == 3
    pd.testing.assert_frame_equal(original_rows, expanded_rows, check_exact=True)


@pytest.mark.parametrize(
    "suffix, hyphen, slash",
    [
        ("a", "split", "preserve"),
        ("b", "preserve_and_split", "preserve"),
        ("c", "preserve", "preserve_and_split"),
        ("d", "preserve_and_split", "preserve_and_split"),
    ],
)
def test_p1_configs_change_only_identifiers_and_preprocessing(runner, suffix, hyphen, slash):
    baseline = runner["load_config"](S1_CONFIG.with_name("s2_bm25_f6_v.json"))
    path = S1_CONFIG.with_name(f"s3_bm25_f6_v_p1{suffix}.json")
    assert runner["load_config"](path) == baseline | {
        "config_id": path.stem,
        "experiment_id": "S3",
        "preprocessing": {"id": f"P1{suffix}", "compound_splitting": {
            "hyphen": hyphen, "slash": slash,
        }},
    }


def test_p2_config_changes_only_identifiers_and_preprocessing(runner):
    baseline = runner["load_config"](S1_CONFIG.with_name("s2_bm25_f6_v.json"))
    path = S1_CONFIG.with_name("s3_bm25_f6_v_p2.json")
    assert runner["load_config"](path) == baseline | {
        "config_id": path.stem,
        "experiment_id": "S3",
        "preprocessing": {"id": "P2", "stemming": {"method": "porter"}},
    }


def test_p3_config_changes_only_identifiers_and_preprocessing(runner):
    baseline = runner["load_config"](S1_CONFIG.with_name("s2_bm25_f6_v.json"))
    path = S1_CONFIG.with_name("s3_bm25_f6_v_p3.json")
    assert runner["load_config"](path) == baseline | {
        "config_id": path.stem,
        "experiment_id": "S3",
        "preprocessing": {"id": "P3", "stopword_removal": {"method": "conservative"}},
    }


@pytest.mark.parametrize(
    "stem, names, query_text, expected",
    [
        ("s2_bm25_f6_v", ["Desk-chair", "Oak"], ["Chair", "Oak/table"], [[], []]),
        ("s3_bm25_f6_v_p1d", ["Desk-chair", "Oak"], ["Chair", "Oak/table"], [[10], [20]]),
        ("s2_bm25_f6_v", ["Chairs", "Fold"], ["Chair", "Folding"], [[], []]),
        ("s3_bm25_f6_v_p2", ["Chairs", "Fold"], ["Chair", "Folding"], [[10], [20]]),
        ("s3_bm25_f6_v_p3", ["the Oak Oak", "the is"], ["the oak", "the is"], [[10], []]),
    ],
)
def test_pipeline_uses_configured_tokenizer_on_documents_queries_and_timed_search(
    runner, monkeypatch, tmp_path, stem, names, query_text, expected,
):
    products = pd.DataFrame({
        "product_id": [10, 20], "product_name": names,
        "product_description": [None, None], "product_features": [None, None],
        "product_class": [None, None], "category hierarchy": [None, None],
    })
    queries = pd.DataFrame({
        "query_id": [1, 2], "query_group_id": [1, 2], "split": ["validation"] * 2,
        "query": query_text,
    })
    labels = pd.DataFrame({
        "query_id": [1, 2], "product_id": [10, 20], "label": ["Exact", "Exact"],
    })
    monkeypatch.setitem(runner, "load_dataset", lambda **_: (products, queries, labels))
    monkeypatch.setitem(runner, "collect_environment", lambda _: {})
    monkeypatch.setitem(runner, "fingerprint", lambda _: "synthetic")
    search_results = {}
    search_query = runner["search_query"]

    def capture_search(*, retriever, query, retrieval_depth, query_method):
        hits = search_query(retriever, query, retrieval_depth, query_method=query_method)
        search_results.setdefault(query["query_id"], []).append(hits)
        return hits

    monkeypatch.setitem(runner, "search_query", capture_search)
    output = tmp_path / "out"
    config_path = S1_CONFIG.with_name(f"{stem}.json")
    monkeypatch.setattr(sys, "argv", [
        "run_sparse.py", "--config", str(config_path), "--output-dir", str(output),
    ])
    runner["main"]()
    predictions = pd.read_csv(output / "predictions.csv")
    returned = predictions.groupby("query_id")["product_id"].agg(list).to_dict()
    assert [returned.get(q, []) for q in (1, 2)] == expected
    assert sum(map(len, search_results.values())) == 22  # Retrieval, warm-up, measured calls.
    for q, ids in enumerate(expected, 1):
        for result_ids, scores in search_results[q]:
            assert result_ids.tolist() == ids
            np.testing.assert_array_equal(scores, search_results[q][0][1])
    latency = pd.read_csv(output / "latency.csv")
    assert latency.groupby("query_id").size().to_dict() == {1: 5, 2: 5}
    if stem == "s3_bm25_f6_v_p3":
        index = json.loads((output / "dataset.json").read_text())["index"]
        assert index == {"n_docs": 2, "vocabulary_size": 1, "avg_doc_length": 1, "n_postings": 1}
        records = pd.read_csv(output / "query_metrics.csv")
        empty_query_recall = records.loc[
            records["query_id"].eq(2) & records["metric"].eq("strict_recall")
        ]
        assert len(empty_query_recall) == 6
        assert empty_query_recall["eligible"].all() and empty_query_recall["value"].eq(0).all()
        summary = json.loads((output / "retrieval_summary.json").read_text())
        assert summary["n_queries"] == 2 and summary["n_empty_results"] == 1
