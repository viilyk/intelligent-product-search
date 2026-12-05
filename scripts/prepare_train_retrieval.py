"""Export resumable, train-only full-catalog retrieval artifacts."""

import argparse
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from intelligent_product_search.data import RELEVANCE_LABELS, fingerprint, load_dataset
from intelligent_product_search.evaluation.relevance import RELEVANCE_GRADES, build_qrels
from intelligent_product_search.preprocessing.query import build_query_text
from intelligent_product_search.preprocessing.representation import build_product_text
from intelligent_product_search.preprocessing.tokenizer import build_tokenizer
from intelligent_product_search.retrieval.bm25 import BM25
from intelligent_product_search.retrieval.dense_config import catalog_cache_identity
from intelligent_product_search.retrieval.dense_config import load_config as load_dense_config
from intelligent_product_search.retrieval.dense_index import DenseIndex
from intelligent_product_search.retrieval.dense_retriever import DenseRetriever
from intelligent_product_search.retrieval.inverted_index import InvertedIndex
from intelligent_product_search.retrieval.top_k import select_top_k

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = (
    "sparse/s3_bm25_f4_p5b.json",
    "sparse/s3_bm25_f6_v_p5b.json",
    "dense/d4_e5_f6.json",
    "dense/d1_minilm_f1.json",
)
LABELS = (*RELEVANCE_LABELS, "Unjudged")
LABEL_BY_GRADE = {grade: label for label, grade in RELEVANCE_GRADES.items()}
CANDIDATE_COLUMNS = (
    "query_id",
    "product_id",
    "retriever_config_id",
    "rank",
    "score",
    "relevance_label",
)
JUDGED_COLUMNS = tuple(column for column in CANDIDATE_COLUMNS if column != "rank")


def load_config(path):
    method = read_json(path)["method"]
    if method == "bm25":
        from run_sparse import load_config as load_sparse_config

        return load_sparse_config(path)
    if method == "dense":
        return load_dense_config(path)
    raise ValueError(f"Unsupported retrieval method: {method}")


def training_inputs(queries, labels):
    train = queries.loc[queries["split"].eq("train")].sort_values("query_id")
    if train.empty or not train["query_id"].is_unique:
        raise ValueError("Expected a nonempty train split with unique query IDs.")
    return train.to_dict("records"), build_qrels(
        labels.loc[labels["query_id"].isin(train["query_id"])]
    )


def build_retriever(config, products, cache_path, cache_identity):
    if config["method"] == "dense":
        from intelligent_product_search.retrieval.encoder import make_encoder

        ids = products["product_id"].to_numpy(dtype=np.int64)
        index = DenseIndex.load(cache_path, cache_identity, ids)
        return DenseRetriever(make_encoder(config["encoder"], device="cpu"), index)

    tokenizer = build_tokenizer(config["preprocessing"])
    representation = config["representation"]
    fields = representation["fields"]
    texts = (
        build_product_text(
            product,
            fields=fields,
            include_feature_keys=representation.get("include_feature_keys", True),
        )
        for product in products[fields].to_dict("records")
    )
    index = InvertedIndex.build(products["product_id"].tolist(), texts, tokenizer)
    return BM25(index, tokenizer, **config["parameters"])


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    with TemporaryDirectory(dir=path.parent, prefix=".json-") as temp:
        staging = Path(temp) / path.name
        staging.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staging.replace(path)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def score_query(config, query, qrels, retriever, positions, pool_size, export_judged, directory):
    started = perf_counter()
    config_id = config["config_id"]
    query_id = int(query["query_id"])
    method = config.get("query_representation", {"method": "original"})["method"]
    scores = retriever.score(build_query_text(query, method=method))
    ids = retriever.index.product_ids
    ranked = select_top_k(scores, ids, pool_size, positive_only=config["method"] == "bm25")
    with TemporaryDirectory(dir=directory.parent, prefix=f".{query_id}-") as temp:
        staging = Path(temp)
        write_csv(
            staging / "candidates.csv",
            CANDIDATE_COLUMNS,
            (
                (
                    query_id,
                    pid,
                    config_id,
                    rank,
                    float(scores[position]),
                    LABEL_BY_GRADE.get(qrels.get(pid), "Unjudged"),
                )
                for rank, position in enumerate(ranked, 1)
                for pid in (int(ids[position]),)
            ),
        )
        names = ["candidates.csv"]
        if export_judged:
            write_csv(
                staging / "judged_scores.csv",
                JUDGED_COLUMNS,
                (
                    (query_id, pid, config_id, float(scores[positions[pid]]), LABEL_BY_GRADE[grade])
                    for pid, grade in sorted(qrels.items())
                ),
            )
            names.append("judged_scores.csv")
        write_json(
            staging / "metadata.json",
            {
                "query_id": query_id,
                "retriever_config_id": config_id,
                "seconds": perf_counter() - started,
                "sha256": {name: fingerprint(staging / name) for name in names},
            },
        )
        staging.rename(directory)


def inspect_query(directory, query_id, config_id, export_judged, pool_size, qrels):
    metadata = read_json(directory / "metadata.json")
    expected = {"candidates.csv"}
    if export_judged:
        expected.add("judged_scores.csv")
    if (
        metadata["query_id"] != query_id
        or metadata["retriever_config_id"] != config_id
        or set(metadata["sha256"]) != expected
        or any(
            fingerprint(directory / name) != checksum
            for name, checksum in metadata["sha256"].items()
        )
    ):
        raise ValueError(f"Invalid query artifact: {directory}")
    counts = Counter(dict.fromkeys(LABELS, 0))
    seen = set()
    negatives = set()
    previous_order = None
    with (directory / "candidates.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != CANDIDATE_COLUMNS:
            raise ValueError(f"Invalid candidate schema: {directory}")
        for rank, row in enumerate(reader, 1):
            pid = int(row["product_id"])
            label = row["relevance_label"]
            score = float(row["score"])
            order = (-score, pid)
            if (
                rank > pool_size
                or int(row["rank"]) != rank
                or int(row["query_id"]) != query_id
                or row["retriever_config_id"] != config_id
                or pid in seen
                or label != LABEL_BY_GRADE.get(qrels.get(pid), "Unjudged")
                or not np.isfinite(score)
                or (previous_order is not None and order < previous_order)
            ):
                raise ValueError(f"Invalid candidate row: {directory}")
            previous_order = order
            seen.add(pid)
            counts[label] += 1
            if label == "Irrelevant":
                negatives.add(pid)
    return (
        counts,
        negatives,
        metadata["seconds"],
        sum(file.stat().st_size for file in directory.iterdir() if file.is_file()),
    )


def prepare_retriever(config, products, train, qrels, fingerprints, args):
    started = perf_counter()
    config_id = config["config_id"]
    path = args.output_dir / config_id
    cache_path = args.indexes_dir / config_id
    cache_identity = None
    cache_checksums = None
    if config["method"] == "dense":
        cache_identity = catalog_cache_identity(config, fingerprints["product.csv"])
        cache = read_json(cache_path / "metadata.json")
        if cache["identity"] != cache_identity:
            raise ValueError(f"Incompatible dense cache: {cache_path}")
        cache_checksums = cache["sha256"]
    manifest = {
        "format_version": 1,
        "split": "train",
        "pool_size": args.pool_size,
        "export_judged_scores": args.judged_scores,
        "train_query_ids": [int(query["query_id"]) for query in train],
        "catalog_size": len(products),
        "fingerprints": fingerprints,
        "retriever_config": config,
        "catalog_cache_checksums": cache_checksums,
    }
    if path.exists():
        if read_json(path / "config.json") != manifest:
            raise ValueError(f"Existing artifact configuration differs: {path}")
    else:
        with TemporaryDirectory(dir=args.output_dir, prefix=f".{config_id}-") as temp:
            staging = Path(temp)
            write_json(staging / "config.json", manifest)
            (staging / "queries").mkdir()
            staging.rename(path)

    retriever = None
    positions = {}
    initialization_seconds = 0.0
    totals = Counter(dict.fromkeys(LABELS, 0))
    per_query = {}
    negatives = set()
    seconds = 0.0
    artifact_bytes = (path / "config.json").stat().st_size
    reused = 0
    for query in train:
        query_id = int(query["query_id"])
        directory = path / "queries" / str(query_id)
        if directory.exists():
            reused += 1
        else:
            if retriever is None:
                init_started = perf_counter()
                retriever = build_retriever(config, products, cache_path, cache_identity)
                if args.judged_scores:
                    positions = {int(pid): i for i, pid in enumerate(retriever.index.product_ids)}
                initialization_seconds = perf_counter() - init_started
            score_query(
                config,
                query,
                qrels.get(query_id, {}),
                retriever,
                positions,
                args.pool_size,
                args.judged_scores,
                directory,
            )
        counts, confirmed, elapsed, size = inspect_query(
            directory,
            query_id,
            config_id,
            args.judged_scores,
            args.pool_size,
            qrels.get(query_id, {}),
        )
        totals.update(counts)
        negatives.update((query_id, pid) for pid in confirmed)
        per_query[query_id] = {
            "candidates": sum(counts.values()),
            "confirmed_irrelevant": len(confirmed),
        }
        seconds += elapsed
        artifact_bytes += size

    covered = sum(row["confirmed_irrelevant"] > 0 for row in per_query.values())
    summary = {
        "retriever_config_id": config_id,
        "n_queries": len(train),
        "candidate_count": sum(totals.values()),
        "judged_score_count": sum(map(len, qrels.values())) if args.judged_scores else 0,
        "relevance_distribution": dict(totals),
        "per_query": per_query,
        "queries_with_confirmed_irrelevant": covered,
        "negative_query_coverage": covered / len(train),
        "artifact_bytes_excluding_summaries": artifact_bytes,
        "query_export_seconds_all_completed": seconds,
        "retriever_initialization_seconds_this_invocation": initialization_seconds,
        "wall_seconds_this_invocation": perf_counter() - started,
        "reused_query_artifacts": reused,
    }
    write_json(path / "summary.json", summary)
    return summary, negatives


def summarize_overlap(pools):
    rows = []
    for (name_a, a), (name_b, b) in combinations(pools.items(), 2):
        intersection, union = a & b, a | b
        rows.append(
            {
                "retriever_a": name_a,
                "retriever_b": name_b,
                "shared_query_product_pairs": len(intersection),
                "union_query_product_pairs": len(union),
                "jaccard": len(intersection) / len(union) if union else None,
                "queries_with_shared_confirmed_irrelevant": len({qid for qid, _ in intersection}),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, action="append", help="Repeat to replace the defaults."
    )
    parser.add_argument("--pool-size", type=int, default=1000)
    parser.add_argument(
        "--judged-scores", action="store_true", help="Export all judged train scores separately."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/wands")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--indexes-dir", type=Path, default=ROOT / "results/dense/catalog_indexes")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/train_retrieval")
    args = parser.parse_args()
    if args.pool_size <= 0:
        parser.error("--pool-size must be positive.")
    paths = args.config or [ROOT / "configs" / name for name in DEFAULT_CONFIGS]
    configs = [load_config(path) for path in paths]
    if len({config["config_id"] for config in configs}) != len(configs):
        parser.error("Retriever config IDs must be unique.")
    products, queries, labels = load_dataset(args.data_dir, args.splits_dir)
    train, qrels = training_inputs(queries, labels)
    fingerprints = {
        file.name: fingerprint(file)
        for file in (
            args.data_dir / "product.csv",
            args.data_dir / "query.csv",
            args.data_dir / "label.csv",
            args.splits_dir / "query_splits.csv",
            args.splits_dir / "split_config.json",
        )
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries, pools, failures = {}, {}, {}
    for config in configs:
        config_id = config["config_id"]
        print(f"{config_id}: preparing train retrieval artifacts", flush=True)
        try:
            summaries[config_id], pools[config_id] = prepare_retriever(
                config, products, train, qrels, fingerprints, args
            )
        # Keep independent retrievers resumable after tokenizer, model or I/O failures.
        except Exception as error:  # noqa: BLE001
            failures[config_id] = f"{type(error).__name__}: {error}"
            print(f"{config_id}: {failures[config_id]}", file=sys.stderr, flush=True)
    write_json(
        args.output_dir / "summary.json",
        {
            "split": "train",
            "pool_size": args.pool_size,
            "completed_retrievers": list(summaries),
            "failed_retrievers": failures,
            "confirmed_irrelevant_overlap": summarize_overlap(pools),
        },
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
