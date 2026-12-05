import json
import sys
from itertools import product
from pathlib import Path
from runpy import run_path

import numpy as np
import pandas as pd
import pytest

from intelligent_product_search.retrieval import hybrid_artifacts

from . import test_hybrid_artifacts

ROOT = Path(__file__).resolve().parents[2]
artifacts = test_hybrid_artifacts.artifacts
RRF_ID = "h1_l50_a25_rrf_k30"
SCORE_ID = "h1_l50_a50_score"
BASELINE_ID = "s3_bm25_f6_v_p5b_l50"


@pytest.fixture
def runner():
    return run_path(str(ROOT / "scripts/run_hybrid.py"))["main"].__globals__


def test_grid_contains_every_agreed_configuration_once(runner):
    configs = runner["build_configurations"]()
    assert configs == runner["build_configurations"]()
    assert len({c.config_id for c in configs}) == len(configs) == 328

    pairs = {
        "H1": ("s3_bm25_f6_v_p5b", "d4_e5_f6"),
        "H2": ("s3_bm25_f6_v_p5b", "d4_e5_f7"),
        "H3": ("s3_bm25_f7_p5b", "d4_e5_f6"),
        "H4": ("s3_bm25_f7_p5b", "d3_e5_f5"),
        "H5": ("s3_bm25_f4_p5b", "d1_minilm_f1"),
    }
    depths = (50, 100, 200, 500)
    weights = (0.25, 0.5, 0.75)
    for method, smoothings in (("rrf", (10, 30, 60, 100)), ("score", (None,))):
        selected = [c for c in configs if c.method == method]
        assert len(selected) == {"rrf": 240, "score": 60}[method]
        assert {(c.pair_id, c.source_depth, c.alpha, c.rrf_k) for c in selected} == set(
            product(pairs, depths, weights, smoothings)
        )
        assert all((c.sparse_config_id, c.dense_config_id) == pairs[c.pair_id] for c in selected)
    assert {
        (c.sparse_config_id or c.dense_config_id, c.source_depth)
        for c in configs
        if c.method == "baseline"
    } == set(product({source for pair in pairs.values() for source in pair}, depths))


def test_synthetic_run_reuses_sources_slices_and_passes_fusion_settings(
    runner, artifacts, tmp_path, monkeypatch
):
    calls = {"rrf": [], "score": []}
    reads = []
    read = hybrid_artifacts._read_rankings

    def track_read(path, *args):
        reads.append(path)
        return read(path, *args)

    monkeypatch.setattr(hybrid_artifacts, "_read_rankings", track_read)

    def wrap_fusion(method, original):
        def track(sparse, dense, **kwargs):
            calls[method].append((sparse, dense, kwargs))
            return original(sparse, dense, **kwargs)

        return track

    for method, name in (("rrf", "reciprocal_rank_fusion"), ("score", "weighted_score_fusion")):
        monkeypatch.setitem(runner, name, wrap_fusion(method, runner[name]))

    output = tmp_path / "hybrid"
    runner["run_experiment"](
        **artifacts,
        output_dir=output,
        config_ids=(SCORE_ID, RRF_ID, BASELINE_ID),
        export_ids=(SCORE_ID,),
    )

    assert len(reads) == len(set(reads)) == 7
    for method, kwargs in (
        ("rrf", {"alpha": 0.25, "k": 30, "top_k": 500}),
        ("score", {"alpha": 0.5, "top_k": 500}),
    ):
        assert len(calls[method]) == 2
        for (sparse, dense, actual), sparse_ids in zip(calls[method], ([9, 1], []), strict=True):
            np.testing.assert_array_equal(sparse[0], sparse_ids)
            np.testing.assert_array_equal(dense[0], np.arange(1, 51))
            np.testing.assert_allclose(dense[1], 1 - np.arange(1, 51) / 250)
            assert actual == kwargs

    assert {path.name for path in output.iterdir()} == {
        "run_manifest.json",
        "configurations.csv",
        "metrics_summary.csv",
        "per_query_metrics.csv",
        "candidate_pool_stats.csv",
        "predictions",
    }
    configs = pd.read_csv(output / "configurations.csv")
    assert set(configs["config_id"]) == {RRF_ID, SCORE_ID, BASELINE_ID}
    assert list(configs) == [
        "config_id",
        "method",
        "source_depth",
        "sparse_config_id",
        "dense_config_id",
        "pair_id",
        "alpha",
        "rrf_k",
    ]

    per_query = pd.read_csv(output / "per_query_metrics.csv")
    summary = pd.read_csv(output / "metrics_summary.csv")
    assert set(per_query["split"]) == {"validation"}
    assert set(per_query["config_id"]) == set(summary["config_id"]) == set(configs["config_id"])
    assert per_query.groupby("config_id").size().tolist() == [92, 92, 92]
    assert set(per_query.query("metric == 'strict_recall'")["k"]) == {10, 20, 50, 100, 200, 500}
    oracle = per_query.query("config_id == @SCORE_ID and metric == 'ndcg_oracle' and k == 10")
    assert set(oracle["pool_size"]) == {50, 100, 200, 500}
    np.testing.assert_array_equal(oracle["value"], np.ones(8))
    primary = summary.query("metric == 'strict_r_cap' and k == 50 and config_id == @SCORE_ID")
    assert primary[["mean", "n_eligible", "n_queries"]].iloc[0].tolist() == [1, 1, 2]
    baseline = per_query.query(
        "metric == 'ndcg_oracle' and k == 10 and query_id == 20 and config_id == @BASELINE_ID"
    )
    np.testing.assert_array_equal(baseline["value"], np.zeros(4))

    stats = pd.read_csv(output / "candidate_pool_stats.csv")
    assert stats[["pair_id", "source_depth", "query_id"]].values.tolist() == [
        ["H1", 50, 10],
        ["H1", 50, 20],
    ]
    assert stats[
        [
            "sparse_size",
            "dense_size",
            "intersection_size",
            "union_size",
            "fused_size",
            "jaccard_overlap",
            "sparse_only_strict",
            "dense_only_broad",
        ]
    ].values.tolist() == [[2, 50, 2, 50, 50, 0.04, 0, 0], [0, 50, 0, 50, 50, 0, 0, 1]]

    assert [path.name for path in (output / "predictions").iterdir()] == [f"{SCORE_ID}.csv"]
    predictions = pd.read_csv(output / "predictions" / f"{SCORE_ID}.csv")
    assert list(predictions) == ["query_id", "product_id", "rank", "score"]
    first = predictions.query("query_id == 10 and rank == 1").iloc[0]
    assert first["product_id"] == 9
    assert first["score"] == pytest.approx((1 + 41 / 49) / 2)
    assert predictions.groupby("query_id").size().tolist() == [50, 50]

    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["configuration_counts"] == {"rrf": 1, "score": 1, "baseline": 1}
    assert manifest["validation_query_ids"] == [10, 20]
    assert set(manifest["dataset"]["fingerprints"]) == {
        "product.csv",
        "query.csv",
        "label.csv",
        "query_splits.csv",
        "split_config.json",
    }
    assert len(manifest["source_runs"]) == 7
    assert all(len(source["rankings_sha256"]) == 64 for source in manifest["source_runs"].values())


def test_pool_statistics_keep_uncapped_union_and_exclusive_relevance(runner):
    sparse = (np.arange(1, 401), np.ones(400))
    dense = (np.arange(350, 850), np.ones(500))
    stats = runner["_hybrid_pool_stats"](
        "H4", 500, 33, sparse, dense, {1: 2, 350: 2, 401: 1, 402: 0}
    )

    assert stats["intersection_size"] == 51
    assert stats["union_size"] == 849
    assert stats["fused_size"] == 500
    assert stats["jaccard_overlap"] == 51 / 849
    assert stats["sparse_only_strict"] == stats["sparse_only_broad"] == 1
    assert stats["dense_only_strict"] == 0
    assert stats["dense_only_broad"] == 1


def test_runner_uses_each_selected_pairs_own_source_artifacts(
    runner, artifacts, tmp_path, monkeypatch
):
    results = artifacts["results_dir"]
    sparse = results / "sparse/s3_bm25_f7_p5b/predictions.csv"
    dense = results / "dense/d3_e5_f5/predictions.csv"
    sparse.write_text(sparse.read_text().replace("10,9,1,", "10,11,1,"), encoding="utf-8")
    dense.write_text(dense.read_text().replace("10,1,1,", "10,501,1,"), encoding="utf-8")
    combine = runner["_combine"]
    first_ids = []

    def track(config, sparse_ranking, dense_ranking):
        if sparse_ranking[0].size:
            first_ids.append((config.pair_id, sparse_ranking[0][0], dense_ranking[0][0]))
        return combine(config, sparse_ranking, dense_ranking)

    monkeypatch.setitem(runner, "_combine", track)
    runner["run_experiment"](
        **artifacts,
        output_dir=tmp_path / "output",
        config_ids=(SCORE_ID, "h4_l50_a50_score"),
    )
    assert first_ids == [("H1", 9, 1), ("H4", 11, 501)]


def test_cli_reproduces_selected_exports_and_refuses_to_overwrite(
    runner, artifacts, tmp_path, monkeypatch
):
    first, second = tmp_path / "first", tmp_path / "second"
    paths = [
        arg for key, path in artifacts.items() for arg in (f"--{key.replace('_', '-')}", str(path))
    ]
    args = [
        "run_hybrid.py",
        *paths,
        "--config-id",
        SCORE_ID,
        "--export-predictions",
        SCORE_ID,
    ]
    for output in (first, second):
        monkeypatch.setattr(sys, "argv", args + ["--output-dir", str(output)])
        runner["main"]()

    for path in first.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (second / path.relative_to(first)).read_bytes()
    with pytest.raises(FileExistsError, match="already exists"):
        runner["main"]()


def test_predictions_are_not_saved_by_default(runner, artifacts, tmp_path):
    output = tmp_path / "hybrid"
    runner["run_experiment"](**artifacts, output_dir=output, config_ids=(BASELINE_ID,))
    assert not (output / "predictions").exists()
    assert pd.read_csv(output / "candidate_pool_stats.csv").empty


@pytest.mark.parametrize(
    "config_ids,export_ids,message",
    [
        (("unknown",), (), "Unknown configuration IDs"),
        ((RRF_ID,), (SCORE_ID,), "Prediction exports must be evaluated"),
    ],
)
def test_invalid_selections_fail_before_loading_inputs(
    runner, tmp_path, config_ids, export_ids, message
):
    with pytest.raises(ValueError, match=message):
        runner["run_experiment"](
            configs_dir=tmp_path,
            results_dir=tmp_path,
            data_dir=tmp_path,
            splits_dir=tmp_path,
            output_dir=tmp_path / "output",
            config_ids=config_ids,
            export_ids=export_ids,
        )
