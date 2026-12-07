"""Evaluate a pinned dense index on the frozen validation split."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from intelligent_product_search.benchmarking.environment import collect_environment
from intelligent_product_search.benchmarking.latency import measure_latency, summarize_latency
from intelligent_product_search.benchmarking.memory import (
    array_memory_bytes,
    estimate_object_memory_bytes,
)
from intelligent_product_search.data import fingerprint, load_dataset
from intelligent_product_search.evaluation.aggregation import aggregate_metrics
from intelligent_product_search.evaluation.evaluator import evaluate_retrieval
from intelligent_product_search.evaluation.relevance import build_qrels
from intelligent_product_search.evaluation.validation import validate_retrieval_parameters
from intelligent_product_search.preprocessing.query import build_query_text
from intelligent_product_search.retrieval.dense_config import catalog_cache_identity, load_config
from intelligent_product_search.retrieval.dense_index import DenseIndex
from intelligent_product_search.retrieval.dense_retriever import DenseRetriever
from intelligent_product_search.retrieval.encoder import make_encoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
N_WARMUP = 10
N_PASSES = 5
SEED = 42


def run_experiment(
    config: dict, data_dir: Path, splits_dir: Path, indexes_dir: Path, output_dir: Path
) -> None:
    evaluation = config["evaluation"]
    if evaluation["split"] != "validation":
        raise ValueError("Only validation evaluation is currently supported.")
    depth = evaluation["retrieval_depth"]
    retrieval_cutoffs = evaluation["retrieval_cutoffs"]
    ranking_cutoffs = evaluation["ranking_cutoffs"]
    pool_sizes = evaluation["pool_sizes"]
    validate_retrieval_parameters(depth, retrieval_cutoffs, ranking_cutoffs, pool_sizes)
    if depth > 500:
        raise ValueError("Dense retrieval depth cannot exceed 500.")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    products, queries, labels = load_dataset(data_dir=data_dir, splits_dir=splits_dir)
    selected_queries = (
        queries.loc[queries["split"].eq("validation")]
        .sort_values("query_id")
        .reset_index(drop=True)
    )
    if selected_queries.empty:
        raise ValueError("Selected split is empty.")
    selected_labels = labels.loc[labels["query_id"].isin(selected_queries["query_id"])]
    qrels = build_qrels(selected_labels)
    product_ids = products["product_id"].to_numpy(dtype=np.int64)
    fingerprints = {
        file.name: fingerprint(file)
        for file in (
            data_dir / "product.csv",
            data_dir / "query.csv",
            data_dir / "label.csv",
            splits_dir / "query_splits.csv",
            splits_dir / "split_config.json",
        )
    }

    config_id = config["config_id"]
    index_path = indexes_dir / config_id
    identity = catalog_cache_identity(config, fingerprints["product.csv"])
    print(f"Loading validated catalog index for {config_id}...", flush=True)
    started = perf_counter()
    index = DenseIndex.load(index_path, identity, product_ids)
    index_load_seconds = perf_counter() - started
    metadata = json.loads((index_path / "metadata.json").read_text(encoding="utf-8"))

    started = perf_counter()
    # Query inference follows the CPU reference even for a GPU-built R4 catalog.
    encoder = make_encoder(config["encoder"], device="cpu")
    retriever = DenseRetriever(encoder, index)
    model_init_seconds = perf_counter() - started
    query_method = config["query_representation"]["method"]

    def search_query(query: dict) -> tuple[np.ndarray, np.ndarray]:
        return retriever.search(build_query_text(query, method=query_method), k=depth)

    print(f"Retrieving and evaluating {len(selected_queries)} validation queries...", flush=True)
    records = selected_queries.to_dict("records")
    predictions = {}
    prediction_rows = []
    for query in records:
        ids, scores = search_query(query)
        query_id = int(query["query_id"])
        predictions[query_id] = ids.tolist()
        prediction_rows.extend(
            (query_id, int(product_id), rank, float(score))
            for rank, (product_id, score) in enumerate(zip(ids, scores, strict=True), start=1)
        )
    predictions_df = pd.DataFrame(
        prediction_rows, columns=["query_id", "product_id", "rank", "score"]
    )
    query_metrics = evaluate_retrieval(
        predictions=predictions,
        queries=selected_queries,
        qrels=qrels,
        catalog_ids=set(product_ids),
        config_id=config_id,
        retrieval_depth=depth,
        retrieval_cutoffs=retrieval_cutoffs,
        ranking_cutoffs=ranking_cutoffs,
        pool_sizes=pool_sizes,
    )
    aggregate = aggregate_metrics(query_metrics)
    lengths = np.array([len(ids) for ids in predictions.values()])
    retrieval_summary = {
        "n_queries": len(predictions),
        "n_empty_results": int((lengths == 0).sum()),
        "min_candidates": int(lengths.min()),
        "max_candidates": int(lengths.max()),
        "mean_candidates": float(lengths.mean()),
        "median_candidates": float(np.median(lengths)),
        "n_queries_below_k": {str(k): int((lengths < k).sum()) for k in retrieval_cutoffs},
    }

    print("Benchmarking fresh single-query retrieval...", flush=True)
    latencies = measure_latency(
        search_query, records, n_warmup=N_WARMUP, n_passes=N_PASSES, seed=SEED
    )
    latency_df = pd.DataFrame(
        {
            "pass": np.repeat(np.arange(1, N_PASSES + 1), len(records)),
            "query_id": np.tile(selected_queries["query_id"].to_numpy(), N_PASSES),
            "latency_ms": latencies.ravel(),
        }
    )
    index_arrays = (index.embeddings, index.product_ids)
    index_estimated_bytes = estimate_object_memory_bytes((index, *index_arrays))
    model_tensor_bytes = sum(
        tensor.numel() * tensor.element_size()
        for tensors in (encoder.model.parameters(), encoder.model.buffers())
        for tensor in tensors
    )
    benchmark = {
        "index_build_seconds": None,
        "index_load_seconds": index_load_seconds,
        "model_init_seconds": model_init_seconds,
        "catalog_cache_reused": True,
        "catalog_encoding": metadata["encoding"],
        "latency": {
            "retrieval_depth": depth,
            "n_warmup": N_WARMUP,
            "n_passes": N_PASSES,
            "seed": SEED,
            **summarize_latency(latencies),
        },
        "memory": {
            "index_array_bytes": array_memory_bytes(index_arrays),
            "index_estimated_bytes": index_estimated_bytes,
            "index_serialized_bytes": sum(
                (index_path / name).stat().st_size
                for name in ("embeddings.npy", "product_ids.npy", "metadata.json")
            ),
            "model_tensor_bytes": model_tensor_bytes,
            "retriever_estimated_bytes": index_estimated_bytes + model_tensor_bytes,
        },
    }
    dataset_info = {
        "n_products": len(products),
        "n_queries": len(queries),
        "n_clean_judgments": len(labels),
        "evaluation_split": "validation",
        "n_evaluation_queries": len(selected_queries),
        "n_evaluation_judgments": len(selected_labels),
        "fingerprints": fingerprints,
        "index": {
            "n_docs": len(index.product_ids),
            "dimensions": index.embeddings.shape[1],
            "dtype": index.embeddings.dtype.name,
        },
    }
    environment = collect_environment(PROJECT_ROOT)
    environment["software"].update(
        {
            package: version(package)
            for package in ("torch", "transformers", "sentence-transformers", "tokenizers")
        }
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp:
        staging = Path(temp)
        for name, data in (
            ("config", config),
            ("environment", environment),
            ("dataset", dataset_info),
            ("benchmark", benchmark),
            ("retrieval_summary", retrieval_summary),
        ):
            (staging / f"{name}.json").write_text(
                json.dumps(data, indent=4, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        for name, frame in (
            ("predictions", predictions_df),
            ("query_metrics", query_metrics),
            ("aggregate_metrics", aggregate),
            ("latency", latency_df),
        ):
            frame.to_csv(staging / f"{name}.csv", index=False)
        if output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        staging.rename(output_dir)
    print(f"Results: {output_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/raw/wands")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data/splits")
    parser.add_argument(
        "--indexes-dir", type=Path, default=PROJECT_ROOT / "results/dense/catalog_indexes"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = args.output_dir or PROJECT_ROOT / "results/dense" / config["config_id"]
    run_experiment(config, args.data_dir, args.splits_dir, args.indexes_dir, output_dir)


if __name__ == "__main__":
    main()
