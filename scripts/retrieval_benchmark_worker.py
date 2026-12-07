"""Numerical workload for the isolated CPU retrieval benchmark workers."""

import csv
import os
from collections import defaultdict
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from prepare_train_retrieval import build_retriever, read_json, write_csv, write_json
from run_hybrid import (
    _combine,
    _export_predictions,
    _prefix,
    _rankings_sha256,
    build_configurations,
)
from threadpoolctl import threadpool_info

from intelligent_product_search.benchmarking.environment import collect_environment
from intelligent_product_search.benchmarking.latency import (
    measure_latency,
    query_schedule,
    summarize_latency,
)
from intelligent_product_search.benchmarking.memory import (
    array_memory_bytes,
    estimate_object_memory_bytes,
)
from intelligent_product_search.data import EXPECTED_SPLIT_SHA256, fingerprint, load_query_splits
from intelligent_product_search.preprocessing.morphology import stem_token
from intelligent_product_search.preprocessing.query import build_query_text
from intelligent_product_search.retrieval.dense_config import catalog_cache_identity
from intelligent_product_search.retrieval.hybrid_artifacts import _read_rankings
from intelligent_product_search.retrieval.hybrid_retriever import HybridRetriever

TOP_K = 50
SEED = 42
SCORE_TOLERANCES = {
    "sparse": (1e-12, 1e-12),
    "dense": (1e-5, 1e-7),
    "rrf": (0.0, 0.0),
    "score": (1e-5, 1e-6),
}


def ranking_difference(actual, expected, *, rtol, atol):
    ids, scores = actual
    ref_ids, ref_scores = expected
    count = min(len(ids), len(ref_ids))
    unequal = np.flatnonzero(ids[:count] != ref_ids[:count])
    finite = bool(np.isfinite(scores).all() and np.isfinite(ref_scores).all())
    ordering_rank = int(unequal[0]) + 1 if unequal.size else None
    if ordering_rank is None and len(ids) != len(ref_ids):
        ordering_rank = count + 1
    aligned = ids[:count] == ref_ids[:count]
    observed = scores[:count][aligned]
    reference = ref_scores[:count][aligned]
    close = (
        np.isfinite(observed)
        & np.isfinite(reference)
        & np.isclose(observed, reference, rtol=rtol, atol=atol)
    )
    bad = np.flatnonzero(~close)
    score_rank = int(np.flatnonzero(aligned)[bad[0]]) + 1 if bad.size else None
    if ordering_rank is None and score_rank is None and finite:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        errors = np.abs(observed - reference) if finite else np.array([])
    max_error = float(errors.max()) if errors.size else None
    return {
        "actual_size": len(ids),
        "expected_size": len(ref_ids),
        "first_order_difference_rank": ordering_rank,
        "actual_product_id": int(ids[ordering_rank - 1])
        if ordering_rank is not None and ordering_rank <= len(ids)
        else None,
        "expected_product_id": int(ref_ids[ordering_rank - 1])
        if ordering_rank is not None and ordering_rank <= len(ref_ids)
        else None,
        "first_score_difference_rank": score_rank,
        "max_aligned_score_error": max_error
        if max_error is not None and np.isfinite(max_error)
        else None,
        "finite_scores": finite,
    }


def _second_since(start):
    return (perf_counter_ns() - start) / 1e9


def _timed(timings, name, operation, *args, **kwargs):
    started = perf_counter_ns()
    result = operation(*args, **kwargs)
    timings[name] = (perf_counter_ns() - started) / 1e6
    return result


def component_search(query, sparse, dense, hybrid, *, top_k=TOP_K):
    """Run the same retrieval stages with separate monotonic timers."""
    timings = {}
    depth = hybrid.source_depth if hybrid is not None else top_k
    if sparse is not None:
        sparse_result = _timed(
            timings, "sparse_retrieval", lambda: sparse.search(build_query_text(query), k=depth)
        )
    if dense is not None:
        vector = _timed(
            timings, "query_encoding", lambda: dense.encode_query(build_query_text(query))
        )
        dense_result = _timed(timings, "dense_index_search", dense.index.search, vector, depth)
    if hybrid is not None:
        ranked = _timed(timings, "fusion", hybrid.fuse, sparse_result, dense_result, k=top_k)
    else:
        ranked = sparse_result if sparse is not None else dense_result
    return ranked, timings


def _parity(queries, sparse, dense, hybrid, config, rankings, output, *, top_k=TOP_K,
            saved_fused=None, match_standalone_budget=False):
    failures = []
    references = {}
    for query in queries:
        query_id = int(query["query_id"])
        text = build_query_text(query)
        depth = top_k if hybrid is None and match_standalone_budget else config.source_depth
        if hybrid is not None:
            live_sparse, live_dense = hybrid.search_sources(text)
        checks = []
        if sparse is not None:
            expected_sparse = _prefix(rankings[config.sparse_config_id][query_id], depth)
            actual = live_sparse if hybrid is not None else sparse.search(text, k=depth)
            checks.append(("sparse", depth, actual, expected_sparse))
        if dense is not None:
            expected_dense = _prefix(rankings[config.dense_config_id][query_id], depth)
            actual = live_dense if hybrid is not None else dense.search(text, k=depth)
            checks.append(("dense", depth, actual, expected_dense))
        if hybrid is not None:
            expected = (
                _prefix(saved_fused[query_id], top_k) if saved_fused is not None
                else _prefix(_combine(config, expected_sparse, expected_dense), top_k)
            )
            references[query_id] = expected
            actual = hybrid.fuse(live_sparse, live_dense, k=top_k)
            checks.append((config.method, top_k, actual, expected))
        for scope, cutoff, actual, expected in checks:
            rtol, atol = SCORE_TOLERANCES[scope]
            mismatch = ranking_difference(actual, expected, rtol=rtol, atol=atol)
            if mismatch is not None:
                failures.append(
                    {"query_id": query_id, "scope": scope, "cutoff": cutoff, **mismatch}
                )
    if references:
        reference_dir = output / "parity_reference"
        reference_dir.mkdir()
        _export_predictions(reference_dir, config.config_id, references)
    return {
        "n_queries": len(queries),
        "score_tolerances_rtol_atol": SCORE_TOLERANCES,
        "passed": not failures,
        "discrepancies": failures,
    }


def _memory_estimates(sparse, dense, dense_cache):
    estimates = {}
    if sparse is not None:
        index = sparse.index
        arrays = [index.product_ids, index.doc_lengths]
        for posting in index.postings.values():
            arrays.extend((posting.doc_ids, posting.term_freqs))
        estimates["sparse"] = {
            "index_serialized_bytes": "N/A",
            "index_array_bytes": array_memory_bytes(arrays),
            "index_estimated_bytes": estimate_object_memory_bytes(index),
            "retriever_estimated_bytes": estimate_object_memory_bytes(
                (index, sparse._idf, sparse._length_norm)
            ),
        }
    if dense is not None:
        index = dense.index
        arrays = (index.embeddings, index.product_ids)
        index_bytes = estimate_object_memory_bytes((index, *arrays))
        model = dense.encoder.model
        tensor_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensors in (model.parameters(), model.buffers())
            for tensor in tensors
        )
        estimates["dense"] = {
            "index_serialized_bytes": sum(
                (dense_cache / name).stat().st_size
                for name in ("embeddings.npy", "product_ids.npy", "metadata.json")
            ),
            "index_array_bytes": array_memory_bytes(arrays),
            "index_estimated_bytes": index_bytes,
            "model_tensor_bytes": tensor_bytes,
            "retriever_estimated_bytes": index_bytes + tensor_bytes,
        }
    return estimates


def _prepare_inputs(args):
    r5 = getattr(args, "r5", False)
    config_id = args.config_id[0]
    r5_configs = build_configurations(r5=True) if r5 else []
    config = next((c for c in r5_configs if c.config_id == config_id), None)
    if config is None:
        saved = args.results_dir / "hybrid/validation"
        config = next(c for c in build_configurations() if c.config_id == config_id)
    else:
        saved = args.results_dir / "hybrid/r5_validation"
    manifest = read_json(saved / "run_manifest.json")
    table = pd.read_csv(saved / "configurations.csv", keep_default_na=False)
    row = table.loc[table["config_id"].eq(config.config_id)].to_dict("records")
    expected = {key: "" if value is None else value for key, value in asdict(config).items()}
    if len(row) != 1 or any(
        str(row[0][key]) != str(value)
        for key, value in expected.items()
        if key not in {"alpha", "rrf_k"}
    ):
        raise ValueError(f"Saved hybrid configuration does not match {config.config_id}.")
    for key in ("alpha", "rrf_k"):
        if (float(row[0][key]) if row[0][key] != "" else None) != getattr(config, key):
            raise ValueError(f"Saved {key} does not match {config.config_id}.")

    paths = (
        args.data_dir / "product.csv",
        args.data_dir / "query.csv",
        args.splits_dir / "query_splits.csv",
        args.splits_dir / "split_config.json",
    )
    fingerprints = {path.name: fingerprint(path) for path in paths}
    saved_fingerprints = manifest["dataset"]["fingerprints"]
    if any(saved_fingerprints.get(name) != value for name, value in fingerprints.items()):
        raise ValueError(
            "Catalog, query or split fingerprint differs from saved hybrid validation."
        )
    if fingerprints["query_splits.csv"] != EXPECTED_SPLIT_SHA256:
        raise ValueError("Frozen split assignment fingerprint mismatch.")

    products = pd.read_csv(paths[0], sep="\t")
    splits = load_query_splits(args.splits_dir)
    validation_ids = sorted(splits.loc[splits["split"].eq("validation"), "query_id"].tolist())
    raw_queries = pd.read_csv(paths[1], sep="\t", usecols=["query_id", "query"])
    queries = raw_queries.loc[raw_queries["query_id"].isin(validation_ids)].sort_values("query_id")
    if (
        len(products) != 42_994
        or len(validation_ids) != 96
        or queries["query_id"].tolist() != validation_ids
        or manifest["validation_query_ids"] != validation_ids
    ):
        raise ValueError("Expected the frozen catalog and all 96 validation queries.")
    del raw_queries, splits

    sources = {}
    history = {}
    rankings = {}
    for family, source_id in (
        ("sparse", config.sparse_config_id),
        ("dense", config.dense_config_id),
    ):
        if source_id is None:
            continue
        path = args.results_dir / family / source_id
        if r5 and source_id.startswith("s4_"):
            root = args.sparse_results_dir
            path = root / source_id if root else Path(manifest["source_runs"][source_id]["directory"])
        source = read_json(path / "config.json")
        source_data = read_json(path / "dataset.json")
        if (
            source != read_json(args.configs_dir / family / f"{source_id}.json")
            or source != manifest["source_runs"][source_id]["config"]
            or source_data["fingerprints"] != saved_fingerprints
            or source.get("query_representation", {"method": "original"}) != {"method": "original"}
        ):
            raise ValueError(f"Source configuration or dataset mismatch for {source_id}.")
        sources[family] = source
        if args.worker_phase == "parity":
            full = _read_rankings(
                path / "predictions.csv",
                set(validation_ids),
                set(products["product_id"]),
                source["method"],
            )
            if _rankings_sha256(full) != manifest["source_runs"][source_id]["rankings_sha256"]:
                raise ValueError(f"Source ranking digest mismatch for {source_id}.")
            rankings[source_id] = full
        if args.worker_phase == "rss":
            bench_path = path / "benchmark.json"
            if bench_path.is_file():
                history[family] = {
                    "path": str(bench_path),
                    "sha256": fingerprint(bench_path),
                    "comparability": "historical scope and runtime settings require review",
                    "environment_path": str(path / "environment.json"),
                    "measurements": {
                        key: value
                        for key, value in read_json(bench_path).items()
                        if key in {"index_build_seconds", "catalog_encoding"}
                    },
                }
    quality = None
    if args.worker_phase == "parity":
        cutoff = args.output_budget if r5 else TOP_K
        if r5 and config_id.startswith("r5-"):
            name = f"{config_id}.csv"
            exported = saved / "predictions" / name
            if fingerprint(exported) != manifest["prediction_file_sha256"][name]:
                raise ValueError(f"Saved fused ranking digest mismatch for {config_id}.")
            rankings[config_id] = _read_rankings(
                exported, set(validation_ids), set(products["product_id"]), config.method
            )

        with (saved / "metrics_summary.csv").open(newline="", encoding="utf-8") as file:
            rows = [
                row
                for row in csv.DictReader(file)
                if row["config_id"] == config.config_id
                and row["split"] == "validation"
                and row["metric"] == "strict_r_cap"
                and row["k"] == str(cutoff)
            ]
        if len(rows) != 1 or rows[0]["n_eligible"] != "76" or rows[0]["n_queries"] != "96":
            raise ValueError(
                f"Saved validation quality is missing or incompatible for {config.config_id}."
            )
        quality = float(rows[0]["mean"])
        if not 0 <= quality <= 1:
            raise ValueError(f"Saved Strict R-cap@{cutoff} is outside [0, 1].")
    return (
        products,
        queries.to_dict("records"),
        config,
        sources,
        rankings,
        fingerprints,
        history,
        quality,
    )


def _write_timings(directory, phase, measurements, queries):
    scopes = {name: summarize_latency(values) for name, values in measurements.items()}
    write_csv(
        directory / f"{phase}_latency.csv",
        ("scope", "pass", "query_id", "latency_ms"),
        (
            (scope, index, q["query_id"], value)
            for scope, values in measurements.items()
            for index, row in enumerate(values, 1)
            for q, value in zip(queries, row, strict=True)
        ),
    )
    return scopes


def run_worker(args, marker, thread_env, torch_threads):
    torch.set_num_threads(torch_threads["intra_op"])
    torch.set_num_interop_threads(torch_threads["inter_op"])
    r5 = getattr(args, "r5", False)
    top_k = args.output_budget if r5 else TOP_K
    products, queries, config, sources, rankings, fingerprints, history, quality = (
        _prepare_inputs(args)
    )
    if args.smoke:
        queries = queries[:3]
    warmup, passes = (1, 1) if args.smoke else (10, 5)
    phase = args.worker_phase
    if phase == "rss":
        marker("initialization_start")
    started = perf_counter_ns()
    sparse = (
        build_retriever(sources["sparse"], products, None, None) if "sparse" in sources else None
    )
    dense = dense_cache = None
    if "dense" in sources:
        source = sources["dense"]
        dense_cache = args.indexes_dir / source["config_id"]
        identity = catalog_cache_identity(source, fingerprints["product.csv"])
        dense = build_retriever(source, products, dense_cache, identity)
        dense.encoder.model.eval()
    hybrid = (
        HybridRetriever(
            sparse,
            dense,
            source_depth=config.source_depth,
            method=config.method,
            alpha=config.alpha,
            rrf_k=config.rrf_k,
        )
        if config.pair_id is not None
        else None
    )
    retrieval = hybrid or sparse or dense
    # Common input preparation is part of the baseline. Release the catalog
    # frame before online measurements, where only live retriever state is used.
    del products
    initialization = _second_since(started)
    cache_initialized = stem_token.cache_info()._asdict() if sparse is not None else None
    if phase == "rss":
        marker("initialized")

    def search(query):
        return retrieval.search(build_query_text(query), k=top_k)

    output = args.output_dir
    report = {
        "mode": "smoke" if args.smoke else "full",
        "worker_pid": os.getpid(),
        "configuration": asdict(config),
        "phase": phase,
        "query_ids": [q["query_id"] for q in queries],
        "n_warmup": warmup,
        "n_passes": passes,
        "seed": SEED,
        "dataset_fingerprints": fingerprints,
        "source_configs": sources,
        "initialization_seconds": initialization,
        "stem_cache_initialized": cache_initialized,
        "query_batch_size": 1,
        "query_concurrency": 1,
        "dense_wrapper_batch_limit": 16 if dense is not None else None,
        "precision": {
            "sparse_score": "float64" if sparse is not None else None,
            "dense_embeddings": "float32" if dense is not None else None,
        },
    }
    if r5:
        report["output_budget"] = top_k
    if phase == "parity":
        report.update(_parity(queries, sparse, dense, hybrid, config, rankings, output,
                              top_k=top_k, saved_fused=rankings.get(config.config_id),
                              match_standalone_budget=r5))
        report[f"strict_rcap{top_k}"] = quality
    elif phase == "end_to_end":
        timings = measure_latency(search, queries, warmup, passes, SEED)
        report["latency"] = _write_timings(output, phase, {"end_to_end": timings}, queries)
    elif phase == "components":
        samples = defaultdict(list)

        def instrumented(query):
            result, timings = component_search(query, sparse, dense, hybrid, top_k=top_k)
            for name, value in timings.items():
                samples[name, query["query_id"]].append(value)
            return result

        measure_latency(instrumented, queries, warmup, passes, SEED)
        measurements = {
            scope: np.array([samples[scope, q["query_id"]][-passes:] for q in queries]).T
            for scope in dict.fromkeys(name for name, _ in samples)
        }
        report["latency"] = _write_timings(output, phase, measurements, queries)
    else:
        warmups, orders = query_schedule(len(queries), warmup, passes, SEED)
        marker("online_start")
        for order in chain((warmups,), orders):
            for index in order:
                search(queries[index])
        marker("online_end")
        report["memory_estimates"] = _memory_estimates(sparse, dense, dense_cache)
        report["historical_offline"] = history

    effective_torch = {
        "intra_op": torch.get_num_threads(),
        "inter_op": torch.get_num_interop_threads(),
    }
    pools = threadpool_info()
    observable = {
        "openmp": "OMP_NUM_THREADS",
        "openblas": "OPENBLAS_NUM_THREADS",
        "mkl": "MKL_NUM_THREADS",
    }
    inconsistencies = [
        {
            "library": pool["prefix"],
            "expected": int(thread_env[observable[pool["internal_api"]]]),
            "observed": pool["num_threads"],
        }
        for pool in pools
        if pool["internal_api"] in observable
        and pool["num_threads"] is not None
        and pool["num_threads"] != int(thread_env[observable[pool["internal_api"]]])
    ]
    if effective_torch != torch_threads:
        inconsistencies.append(
            {"library": "pytorch", "expected": torch_threads, "observed": effective_torch}
        )
    report["threads"] = {
        "requested_environment": thread_env,
        "requested_pytorch": torch_threads,
        "observed_pytorch": effective_torch,
        "observed_runtime_pools": pools,
        "unobservable": ["VECLIB_MAXIMUM_THREADS", "TOKENIZERS_PARALLELISM"]
        + [
            env
            for runtime, env in observable.items()
            if not any(
                pool["internal_api"] == runtime and pool["num_threads"] is not None
                for pool in pools
            )
        ],
        "inconsistencies": inconsistencies,
    }
    report["environment"] = collect_environment(
        Path(__file__).resolve().parents[1], include_git=False
    )
    report["environment"]["software"]["pytorch"] = str(torch.__version__)
    if dense is not None:
        from importlib.metadata import version

        for name in ("sentence-transformers", "transformers", "tokenizers"):
            report["environment"]["software"][name] = version(name)
    report["stem_cache_after_queries"] = (
        stem_token.cache_info()._asdict() if sparse is not None else None
    )
    write_json(output / f"{phase}.json", report)
