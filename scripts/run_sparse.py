import argparse
import json

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from collections.abc import Mapping

from intelligent_product_search.preprocessing.query import (
    SUPPORTED_QUERY_METHODS,
    build_query_text,
)

from intelligent_product_search.data import (
    load_dataset,
    fingerprint,
)
from intelligent_product_search.preprocessing.tokenizer import build_tokenizer
from intelligent_product_search.preprocessing.representation import (
    REPRESENTATION_FIELDS,
    build_product_text,
)
from intelligent_product_search.retrieval.inverted_index import InvertedIndex
from intelligent_product_search.retrieval.bm25 import BM25

from intelligent_product_search.evaluation.relevance import build_qrels
from intelligent_product_search.evaluation.evaluator import evaluate_retrieval
from intelligent_product_search.evaluation.aggregation import aggregate_metrics

from intelligent_product_search.benchmarking.latency import (
    measure_latency,
    summarize_latency,
)
from intelligent_product_search.benchmarking.memory import (
    array_memory_bytes,
    estimate_object_memory_bytes,
)
from intelligent_product_search.benchmarking.environment import collect_environment


PROJECT_ROOT = Path(__file__).resolve().parents[1]

def validate_representation(representation: dict) -> None:
    representation_id = representation["id"]

    if representation_id not in REPRESENTATION_FIELDS:
        raise ValueError("Unsupported product representation.")

    expected_fields = REPRESENTATION_FIELDS[representation_id]

    if representation["fields"] != list(expected_fields):
        raise ValueError(
            f"Invalid fields for representation {representation_id}."
        )

    expected_keys = {"id", "fields"}

    if "product_features" in expected_fields:
        expected_keys.add("include_feature_keys")

        if not isinstance(
            representation.get("include_feature_keys"), bool
        ):
            raise ValueError(
                "include_feature_keys must be explicitly set "
                "to true or false."
            )

    if set(representation) != expected_keys:
        raise ValueError("Unexpected representation parameters.")


def validate_query_representation(representation: dict) -> None:
    if not isinstance(representation, dict):
        raise ValueError("Expected a query representation object.")

    if set(representation) != {"method"}:
        raise ValueError("Unexpected query representation parameters.")

    method = representation["method"]

    if (
        not isinstance(method, str)
        or method not in SUPPORTED_QUERY_METHODS
    ):
        raise ValueError("Unsupported query representation method.")
    

def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        config = json.load(file)

    if config["method"] != "bm25":
        raise ValueError("Unsupported retrieval method.")

    validate_representation(config["representation"])

    validate_query_representation(
        config.get(
            "query_representation",
            {"method": "original"},
        )
    )

    build_tokenizer(config["preprocessing"])

    if config["evaluation"]["split"] != "validation":
        raise ValueError(
            "Only validation evaluation is currently supported."
        )

    config_id = config["config_id"]

    if (
        not isinstance(config_id, str)
        or not config_id
        or config_id in {".", ".."}
        or Path(config_id).name != config_id
    ):
        raise ValueError("Invalid configuration ID.")

    return config


def search_query(
    retriever: BM25,
    query: Mapping[str, object],
    retrieval_depth: int,
    *,
    query_method: str = "original",
) -> tuple[np.ndarray, np.ndarray]:

    text = build_query_text(
        query,
        method=query_method,
    )

    return retriever.search(
        text,
        k=retrieval_depth,
    )


def run_retrieval(
    retriever: BM25,
    queries: pd.DataFrame,
    retrieval_depth: int,
    *,
    query_method: str = "original",
) -> tuple[dict[int, list[int]], pd.DataFrame]:

    predictions = {}
    records = []

    for query in queries.to_dict("records"):
        product_ids, scores = search_query(
            retriever=retriever,
            query=query,
            retrieval_depth=retrieval_depth,
            query_method=query_method,
        )

        query_id = int(query["query_id"])

        predictions[query_id] = product_ids.tolist()

        for rank, (product_id, score) in enumerate(
            zip(product_ids, scores, strict=True),
            start=1,
        ):
            records.append({
                "query_id": query_id,
                "product_id": int(product_id),
                "rank": rank,
                "score": float(score),
            })

    predictions_df = pd.DataFrame.from_records(
        records,
        columns=[
            "query_id",
            "product_id",
            "rank",
            "score",
        ],
    )

    return predictions, predictions_df


def summarize_retrieval(
    predictions: dict[int, list[int]],
    retrieval_cutoffs: list[int],
) -> dict:

    lengths = np.array(
        [len(ids) for ids in predictions.values()],
        dtype=np.int64,
    )

    if lengths.size == 0:
        raise ValueError("Predictions must not be empty.")

    return {
        "n_queries": int(lengths.size),
        "n_empty_results": int(np.sum(lengths == 0)),

        "min_candidates": int(lengths.min()),
        "max_candidates": int(lengths.max()),
        "mean_candidates": float(lengths.mean()),
        "median_candidates": float(np.median(lengths)),

        "n_queries_below_k": {
            str(k): int(np.sum(lengths < k))
            for k in retrieval_cutoffs
        },
    }


def benchmark_retriever(
    retriever: BM25,
    queries: pd.DataFrame,
    retrieval_depth: int,
    index_build_seconds: float,
    model_init_seconds: float,
    n_warmup: int = 10,
    n_passes: int = 5,
    seed: int = 42,
    *,
    query_method: str = "original",
) -> tuple[dict, pd.DataFrame]:

    index = retriever.index

    latencies = measure_latency(
        operation=lambda query: search_query(
            retriever=retriever,
            query=query,
            retrieval_depth=retrieval_depth,
            query_method=query_method,
        ),
        inputs=queries.to_dict("records"),
        n_warmup=n_warmup,
        n_passes=n_passes,
        seed=seed,
    )

    latency_df = pd.DataFrame({
        "pass": np.repeat(
            np.arange(1, n_passes + 1),
            len(queries),
        ),
        "query_id": np.tile(
            queries["query_id"].to_numpy(),
            n_passes,
        ),
        "latency_ms": latencies.ravel(),
    })

    index_array_bytes = array_memory_bytes([
        index.product_ids,
        index.doc_lengths,
        *(
            array
            for posting in index.postings.values()
            for array in (
                posting.doc_ids,
                posting.term_freqs,
            )
        ),
    ])

    benchmark = {
        "index_build_seconds": index_build_seconds,
        "model_init_seconds": model_init_seconds,

        "latency": {
            "retrieval_depth": retrieval_depth,
            "n_warmup": n_warmup,
            "n_passes": n_passes,
            "seed": seed,
            **summarize_latency(latencies),
        },

        "memory": {
            "index_array_bytes": index_array_bytes,
            "index_estimated_bytes":
                estimate_object_memory_bytes(index),
            "retriever_estimated_bytes":
                estimate_object_memory_bytes((
                    index,
                    retriever._idf,
                    retriever._length_norm,
                )),
        },
    }

    return benchmark, latency_df


def save_json(data: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")


def run_experiment(
    config: dict,
    data_dir: Path,
    splits_dir: Path,
    output_dir: Path,
) -> None:

    environment = collect_environment(PROJECT_ROOT)

    print("Loading and validating dataset...")

    products, queries, labels = load_dataset(
        data_dir=data_dir,
        splits_dir=splits_dir,
    )

    evaluation = config["evaluation"]
    split = evaluation["split"]
    retrieval_depth = evaluation["retrieval_depth"]

    query_method = config.get(
        "query_representation",
        {"method": "original"},
    )["method"]

    tokenizer = build_tokenizer(config["preprocessing"])

    selected_queries = (
        queries.loc[queries["split"] == split]
        .sort_values("query_id")
        .reset_index(drop=True)
    )

    if selected_queries.empty:
        raise ValueError("Selected split is empty.")

    selected_labels = labels.loc[
        labels["query_id"].isin(
            selected_queries["query_id"]
        )
    ]

    qrels = build_qrels(selected_labels)

    catalog_ids = set(products["product_id"])

    print(f"Catalog size: {len(products):,}")
    print(f"Evaluation split: {split}")
    print(f"Queries: {len(selected_queries)}")


    print("Building inverted index...")

    representation = config["representation"]
    fields = representation["fields"]
    include_feature_keys = representation.get(
        "include_feature_keys", True
    )

    start = perf_counter()

    texts = (
        build_product_text(
            product,
            fields=fields,
            include_feature_keys=include_feature_keys,
        )
        for product in products[fields].to_dict("records")
    )

    index = InvertedIndex.build(
        product_ids=products["product_id"].tolist(),
        texts=texts,
        tokenizer=tokenizer,
    )

    index_build_seconds = perf_counter() - start

    print(f"Vocabulary size: {index.vocabulary_size:,}")
    print(f"Average document length: {index.avg_doc_length:.2f}")
    print(f"Index build time: {index_build_seconds:.3f} s")

    start = perf_counter()

    retriever = BM25(
        index=index,
        tokenizer=tokenizer,
        **config["parameters"],
    )

    model_init_seconds = perf_counter() - start


    print("Running retrieval...")

    predictions, predictions_df = run_retrieval(
        retriever=retriever,
        queries=selected_queries,
        retrieval_depth=retrieval_depth,
        query_method=query_method,
    )

    retrieval_summary = summarize_retrieval(
        predictions=predictions,
        retrieval_cutoffs=evaluation["retrieval_cutoffs"],
    )

    print("Evaluating predictions...")

    query_metrics = evaluate_retrieval(
        predictions=predictions,
        queries=selected_queries,
        qrels=qrels,
        catalog_ids=catalog_ids,
        config_id=config["config_id"],
        retrieval_depth=retrieval_depth,
        retrieval_cutoffs=evaluation["retrieval_cutoffs"],
        ranking_cutoffs=evaluation["ranking_cutoffs"],
        pool_sizes=evaluation["pool_sizes"],
    )

    aggregate = aggregate_metrics(query_metrics)


    print("Benchmarking retriever...")

    benchmark, latency_df = benchmark_retriever(
        retriever=retriever,
        queries=selected_queries,
        retrieval_depth=retrieval_depth,
        index_build_seconds=index_build_seconds,
        model_init_seconds=model_init_seconds,
        query_method=query_method,
    )

    dataset_info = {
        "n_products": len(products),
        "n_queries": len(queries),
        "n_clean_judgments": len(labels),

        "evaluation_split": split,
        "n_evaluation_queries": len(selected_queries),
        "n_evaluation_judgments": len(selected_labels),

        "fingerprints": {
            "product.csv": fingerprint(
                data_dir / "product.csv"
            ),
            "query.csv": fingerprint(
                data_dir / "query.csv"
            ),
            "label.csv": fingerprint(
                data_dir / "label.csv"
            ),
            "query_splits.csv": fingerprint(
                splits_dir / "query_splits.csv"
            ),
            "split_config.json": fingerprint(
                splits_dir / "split_config.json"
            ),
        },

        "index": {
            "n_docs": index.n_docs,
            "vocabulary_size": index.vocabulary_size,
            "avg_doc_length": index.avg_doc_length,
            "n_postings": sum(
                posting.df
                for posting in index.postings.values()
            ),
        },
    }

    print("Saving experiment results...")

    output_dir.mkdir(parents=True, exist_ok=False)

    save_json(config, output_dir / "config.json")
    save_json(environment, output_dir / "environment.json")
    save_json(dataset_info, output_dir / "dataset.json")
    save_json(benchmark, output_dir / "benchmark.json")

    save_json(
        retrieval_summary,
        output_dir / "retrieval_summary.json",
    )

    predictions_df.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    query_metrics.to_csv(
        output_dir / "query_metrics.csv",
        index=False,
    )

    aggregate.to_csv(
        output_dir / "aggregate_metrics.csv",
        index=False,
    )

    latency_df.to_csv(
        output_dir / "latency.csv",
        index=False,
    )

    print("\nExperiment completed.")
    print(f"Results: {output_dir}")

    print("\nAggregate metrics:")
    print(aggregate.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a sparse retrieval experiment."
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "wands",
    )

    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    config = load_config(args.config)

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else (
            PROJECT_ROOT
            / "results"
            / "sparse"
            / config["config_id"]
        )
    )

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}"
        )

    run_experiment(
        config=config,
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()