import csv
import importlib
import json
import os
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from intelligent_product_search.retrieval import hybrid_retriever

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return (
        importlib.import_module("benchmark_retrieval"),
        importlib.import_module("retrieval_benchmark_worker"),
    )


def ranking(ids, scores):
    return np.array(ids, dtype=np.int64), np.array(scores, dtype=np.float64)


@pytest.mark.parametrize(
    "method,k,callee",
    [
        ("rrf", 30, "reciprocal_rank_fusion"),
        ("score", None, "weighted_score_fusion"),
    ],
)
def test_live_hybrid_runs_sequentially_and_forwards_parameters(monkeypatch, method, k, callee):
    calls = []
    left, right = ranking([9], [3]), ranking([2, 9], [0.8, -0.5])

    def sparse(query, k):
        calls.append(("sparse", query, k))
        return left

    def dense(query, k):
        calls.append(("dense", query, k))
        return right

    def fuse(sparse_ranking, dense_ranking, **kwargs):
        assert sparse_ranking is left and dense_ranking is right
        calls.append(kwargs)
        return left

    monkeypatch.setattr(hybrid_retriever, callee, fuse)
    retriever = hybrid_retriever.HybridRetriever(
        SimpleNamespace(search=sparse),
        SimpleNamespace(search=dense),
        source_depth=200,
        method=method,
        alpha=0.25,
        rrf_k=k,
    )
    assert retriever.search("desk") is left
    expected = {"alpha": 0.25, "top_k": 50}
    if k is not None:
        expected["k"] = k
    assert calls == [("sparse", "desk", 200), ("dense", "desk", 200), expected]


def test_live_components_use_same_stages_and_report_durations(modules, monkeypatch):
    _, worker = modules
    ticks = iter([0, 1000000, 1000000, 3000000, 3000000, 6000000, 6000000, 10000000])
    monkeypatch.setattr(worker, "perf_counter_ns", lambda: next(ticks))
    calls = []

    def sparse_search(query, k):
        calls.append(("sparse", query, k))
        return ranking([9], [3])

    def encode(query):
        calls.append(("encode", query))
        return np.array([1])

    def index_search(vector, depth):
        calls.append(("index", vector.item(), depth))
        return ranking([2, 9], [0.8, -0.5])

    sparse = SimpleNamespace(search=sparse_search)
    dense = SimpleNamespace(
        encode_query=encode,
        index=SimpleNamespace(search=index_search),
        search=lambda query, k: index_search(encode(query), k),
    )
    hybrid = hybrid_retriever.HybridRetriever(
        sparse,
        dense,
        source_depth=100,
        method="score",
        alpha=0.5,
    )
    ranked, timing = worker.component_search({"query": "desk"}, sparse, dense, hybrid)
    assert calls == [("sparse", "desk", 100), ("encode", "desk"), ("index", 1, 100)]
    assert timing == {
        "sparse_retrieval": 1,
        "query_encoding": 2,
        "dense_index_search": 3,
        "fusion": 4,
    }
    for actual, expected in zip(ranked, hybrid.search("desk"), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_ranking_difference_checks_scores_order_length_and_finiteness(modules):
    _, worker = modules
    diff = worker.ranking_difference
    expected = ranking([2, 3], [0.2, 0.1])
    assert diff(ranking([2, 3], [0.2, 0.10000005]), expected, rtol=0, atol=1e-7) is None
    reordered = diff(ranking([3, 2], [0.1, 0.2]), expected, rtol=0, atol=0)
    assert reordered["first_order_difference_rank"] == 1
    assert reordered["actual_product_id"] == 3
    assert reordered["expected_product_id"] == 2
    short = diff(ranking([2], [0.3]), expected, rtol=0, atol=0)
    assert short["first_order_difference_rank"] == 2
    assert short["first_score_difference_rank"] == 1
    assert short["max_aligned_score_error"] == pytest.approx(0.1)
    nonfinite = diff(ranking([2, 3], [0.2, np.nan]), expected, rtol=0, atol=0)
    assert nonfinite["first_score_difference_rank"] == 2
    assert not nonfinite["finite_scores"]


def test_parity_checks_each_source_and_exports_hybrid_reference(modules, tmp_path):
    _, worker = modules
    config = next(c for c in worker.build_configurations() if c.config_id == "h2_l200_a50_rrf_k60")
    saved_sparse, saved_dense = ranking([2, 1], [3, 2]), ranking([1, 3], [0.5, 0])
    sparse = SimpleNamespace(search=lambda query, k: saved_sparse)
    dense = SimpleNamespace(search=lambda query, k: ranking([3, 1], [0, 0.5]))
    hybrid = hybrid_retriever.HybridRetriever(
        sparse,
        dense,
        source_depth=200,
        method="rrf",
        alpha=0.5,
        rrf_k=60,
    )
    result = worker._parity(
        [{"query_id": 7, "query": "desk"}],
        sparse,
        dense,
        hybrid,
        config,
        {config.sparse_config_id: {7: saved_sparse}, config.dense_config_id: {7: saved_dense}},
        tmp_path,
    )
    assert not result["passed"]
    assert {(d["query_id"], d["scope"], d["cutoff"]) for d in result["discrepancies"]} == {
        (7, "dense", 200),
        (7, "rrf", 50),
    }
    reference = tmp_path / "parity_reference/predictions" / f"{config.config_id}.csv"
    assert reference.read_text().splitlines()[0] == "query_id,product_id,rank,score"


def test_r5_parity_uses_saved_fused_prefix_at_budget_100(modules, tmp_path):
    _, worker = modules
    config = next(c for c in worker.build_configurations(r5=True)
                  if c.config_id == "r5-aware-d3_l200_a75_score")
    sparse_result = ranking([2, 1], [3, 2])
    dense_result = ranking([1, 3], [0.5, 0])
    sparse = SimpleNamespace(search=lambda query, k: sparse_result)
    dense = SimpleNamespace(search=lambda query, k: dense_result)
    calls = []

    def fuse(sparse_ranking, dense_ranking, *, k):
        calls.append(k)
        return worker._prefix(worker._combine(config, sparse_ranking, dense_ranking), k)

    hybrid = SimpleNamespace(search_sources=lambda _: (sparse_result, dense_result), fuse=fuse)
    result = worker._parity(
        [{"query_id": 7, "query": "desk"}],
        sparse,
        dense,
        hybrid,
        config,
        {config.sparse_config_id: {7: sparse_result}, config.dense_config_id: {7: dense_result}},
        tmp_path,
        top_k=100,
        saved_fused={7: ranking([3], [1])},
    )
    assert calls == [100]
    assert [(d["scope"], d["cutoff"]) for d in result["discrepancies"]] == [("score", 100)]


def test_common_inputs_verify_artifacts_without_loading_relevance_labels(
    modules, tmp_path, monkeypatch
):
    _, worker = modules
    config = next(c for c in worker.build_configurations() if c.config_id == "s3_bm25_f6_v_p5b_l50")
    configs = tmp_path / "configs"
    results = tmp_path / "results"
    saved = results / "hybrid/validation"
    source_dir = results / "sparse" / config.sparse_config_id
    for path in (saved, source_dir, configs / "sparse"):
        path.mkdir(parents=True)
    (tmp_path / "product.csv").write_text(
        "product_id\tproduct_name\n" + "".join(f"{i}\tdesk\n" for i in range(42_994))
    )
    (tmp_path / "query.csv").write_text(
        "query_id\tquery\n" + "".join(f"{i}\tdesk\n" for i in range(97))
    )
    (tmp_path / "query_splits.csv").write_text(
        "query_id,split\n" + "".join(f"{i},validation\n" for i in range(96)) + "96,test\n"
    )
    (tmp_path / "split_config.json").write_text("{}")
    fingerprints = {p.name: worker.fingerprint(p) for p in tmp_path.iterdir() if p.is_file()}
    # The test fixture stands in for the repository's fixed split fingerprint.
    monkeypatch.setattr(worker, "EXPECTED_SPLIT_SHA256", fingerprints["query_splits.csv"])
    source = {"config_id": config.sparse_config_id, "method": "bm25"}
    (source_dir / "config.json").write_text(json.dumps(source))
    (configs / "sparse" / f"{config.sparse_config_id}.json").write_text(json.dumps(source))
    saved_fingerprints = {**fingerprints, "label.csv": "saved judgment fingerprint"}
    (source_dir / "dataset.json").write_text(json.dumps({"fingerprints": saved_fingerprints}))
    (saved / "run_manifest.json").write_text(
        json.dumps(
            {
                "dataset": {"fingerprints": saved_fingerprints},
                "source_runs": {config.sparse_config_id: {"config": source}},
                "validation_query_ids": list(range(96)),
            }
        )
    )
    with (saved / "configurations.csv").open("w", newline="") as file:
        row = worker.asdict(config)
        writer = csv.DictWriter(file, row)
        writer.writeheader()
        writer.writerow(row)
    args = SimpleNamespace(
        results_dir=results,
        configs_dir=configs,
        data_dir=tmp_path,
        splits_dir=tmp_path,
        config_id=[config.config_id],
        worker_phase="end_to_end",
    )
    products, queries, *_ = worker._prepare_inputs(args)
    assert len(products) == 42_994
    assert [q["query_id"] for q in queries] == list(range(96))
    assert not (tmp_path / "label.csv").exists()


@pytest.mark.parametrize("phase", ["end_to_end", "components", "rss"])
def test_worker_outputs_initialization_timing_and_requested_threads(
    modules, tmp_path, monkeypatch, phase
):
    launcher, worker = modules
    config = next(c for c in worker.build_configurations() if c.config_id == "s3_bm25_f6_v_p5b_l50")
    index = SimpleNamespace(
        product_ids=np.array([9]),
        doc_lengths=np.array([1]),
        postings={},
    )
    sparse = SimpleNamespace(
        search=lambda query, k: ranking([9], [1]),
        index=index,
        _idf=np.ones(1),
        _length_norm=np.ones(1),
    )
    queries = [{"query_id": q, "query": "desk"} for q in range(5)]
    monkeypatch.setattr(
        worker,
        "_prepare_inputs",
        lambda args: (
            object(),
            queries,
            config,
            {"sparse": {"method": "bm25"}},
            {},
            {},
            {},
            None,
        ),
    )
    monkeypatch.setattr(worker, "build_retriever", lambda *args: sparse)
    monkeypatch.setattr(worker, "collect_environment", lambda *args, **kwargs: {"software": {}})
    monkeypatch.setattr(
        worker,
        "threadpool_info",
        lambda: [{"internal_api": "openblas", "num_threads": 2, "prefix": "test-blas"}],
    )
    actual = {}
    monkeypatch.setattr(worker.torch, "set_num_threads", lambda n: actual.update(intra_op=n))
    monkeypatch.setattr(
        worker.torch, "set_num_interop_threads", lambda n: actual.update(inter_op=n)
    )
    monkeypatch.setattr(worker.torch, "get_num_threads", lambda: actual["intra_op"])
    monkeypatch.setattr(worker.torch, "get_num_interop_threads", lambda: actual["inter_op"])
    markers = []
    worker.run_worker(
        SimpleNamespace(smoke=True, worker_phase=phase, output_dir=tmp_path),
        markers.append,
        launcher.THREAD_ENV,
        launcher.TORCH_THREADS,
    )
    report = json.loads((tmp_path / f"{phase}.json").read_text())
    assert report["mode"] == "smoke"
    assert report["worker_pid"] == os.getpid()
    assert report["query_ids"] == [0, 1, 2]
    assert report["initialization_seconds"] >= 0
    assert report["threads"]["observed_pytorch"] == {"intra_op": 2, "inter_op": 1}
    assert "VECLIB_MAXIMUM_THREADS" in report["threads"]["unobservable"]
    assert "OPENBLAS_NUM_THREADS" not in report["threads"]["unobservable"]
    if phase == "rss":
        assert tuple(markers) == launcher.RSS_MARKERS
        assert report["memory_estimates"]["sparse"]["index_serialized_bytes"] == "N/A"
        assert not list(tmp_path.glob("*latency.csv"))
    else:
        scope = "end_to_end" if phase == "end_to_end" else "sparse_retrieval"
        assert not markers
        assert report["latency"][scope]["n_measurements"] == 3
        with (tmp_path / f"{phase}_latency.csv").open(newline="") as file:
            csv_rows = list(csv.DictReader(file))
        assert set(csv_rows[0]) == {"scope", "pass", "query_id", "latency_ms"}
        assert [row["query_id"] for row in csv_rows] == ["0", "1", "2"]


def test_isolated_workers_emit_rss_samples_and_surface_failed_phase(modules, tmp_path, monkeypatch):
    launcher, _ = modules
    code = textwrap.dedent("""
        import json, os, sys, time
        from pathlib import Path
        phase, directory = sys.argv[1:]
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["MKL_NUM_THREADS"] == "2"
        assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
        assert os.environ["VECLIB_MAXIMUM_THREADS"] == "2"
        assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
        if phase == "fail":
            print("synthetic worker error", file=sys.stderr)
            raise SystemExit(7)
        if phase == "rss":
            for marker in ("initialization_start", "initialized", "online_start", "online_end"):
                print(marker, flush=True)
                assert sys.stdin.readline().strip() == "ok"
                time.sleep(0.04)
        Path(directory, f"{phase}.json").write_text(json.dumps({
            "pid": os.getpid(), "threads": {"inconsistencies": []},
        }))
    """)
    monkeypatch.setattr(
        launcher,
        "_worker_command",
        lambda args, config, phase, directory: [sys.executable, "-c", code, phase, str(directory)],
    )
    phases = [
        launcher._run_isolated(None, "synthetic", phase, tmp_path)
        for phase in ("end_to_end", "components", "rss")
    ]
    assert len({data["pid"] for data in phases}) == 3
    assert all(data["pid"] != os.getpid() for data in phases)
    summary = json.loads((tmp_path / "rss_summary.json").read_text())
    assert summary["target_interval_ms"] == 10
    assert summary["initialization_peak_rss_bytes"] >= summary["baseline_rss_bytes"] > 0
    assert summary["initialization_peak_rss_bytes"] >= summary["initialized_rss_bytes"] > 0
    assert summary["online_peak_rss_bytes"] > 0
    assert summary["n_samples"] >= 4
    with pytest.raises(RuntimeError, match="synthetic fail: Worker exited with status 7"):
        launcher._run_isolated(None, "synthetic", "fail", tmp_path)
    assert "synthetic worker error" in (tmp_path / "fail.log").read_text()


@pytest.mark.parametrize("smoke", [True, False])
def test_shortlist_selection_excludes_parity_failure_and_smoke_frontier(
    modules, tmp_path, monkeypatch, smoke
):
    launcher, _ = modules
    first, second = launcher.SHORTLIST[:2]
    calls = []

    def isolated(args, config_id, phase, directory):
        calls.append((config_id, phase))
        if phase == "parity":
            return {"passed": config_id == second, "strict_rcap50": 0.66}
        if phase == "rss":
            (directory / "rss_summary.json").write_text(
                json.dumps(
                    {
                        "initialized_rss_bytes": 100,
                        "online_peak_rss_bytes": 120,
                    }
                )
            )
        return {"latency": {"end_to_end": {"p50_ms": 5.0, "p95_ms": 7.0}}}

    monkeypatch.setattr(launcher, "_run_isolated", isolated)
    args = SimpleNamespace(config_id=[second, first], output_dir=tmp_path / "run", smoke=smoke)
    assert launcher._run_shortlist(args) == 1
    assert calls == [(first, "parity"), *((second, phase) for phase in launcher.PHASES)]
    summary = json.loads((args.output_dir / "benchmark_summary.json").read_text())
    assert [r["status"] for r in summary["configurations"]] == ["failed", "ok"]
    assert summary["pareto_frontier_config_ids"] == ([] if smoke else [second])
    with pytest.raises(FileExistsError):
        launcher._run_shortlist(args)
