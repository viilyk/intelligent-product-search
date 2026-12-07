"""Evaluate the hybrid grid using saved WANDS validation rankings."""

import argparse
import csv
import json
import platform
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from intelligent_product_search.data import fingerprint
from intelligent_product_search.evaluation import aggregation, evaluator
from intelligent_product_search.evaluation.aggregation import aggregate_metrics
from intelligent_product_search.evaluation.evaluator import evaluate_retrieval
from intelligent_product_search.evaluation.relevance import QueryQrels, get_relevant_ids
from intelligent_product_search.retrieval import fusion, hybrid_artifacts
from intelligent_product_search.retrieval.fusion import (
    Ranking,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)
from intelligent_product_search.retrieval.hybrid_artifacts import (
    HYBRID_EVALUATION,
    HYBRID_PAIRS,
    R5_PAIRS,
    SOURCE_DEPTHS,
    load_hybrid_inputs,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPARSE_WEIGHTS = (0.25, 0.5, 0.75)
RRF_SMOOTHING = (10, 30, 60, 100)
MAX_DEPTH = HYBRID_EVALUATION["retrieval_depth"]


@dataclass(frozen=True)
class Configuration:
    config_id: str
    method: str
    source_depth: int
    sparse_config_id: str | None = None
    dense_config_id: str | None = None
    pair_id: str | None = None
    alpha: float | None = None
    rrf_k: int | None = None


def build_configurations(*, r5: bool = False) -> list[Configuration]:
    """Build the joint hybrid grid and unique source-depth-matched baselines."""
    pairs = R5_PAIRS if r5 else HYBRID_PAIRS
    depths = (100, 200, 500) if r5 else SOURCE_DEPTHS
    configs = []
    for (pair_id, (sparse_id, dense_id)), depth, alpha in product(
        pairs.items(), depths, SPARSE_WEIGHTS
    ):
        suffix = f"{pair_id.lower()}_l{depth}_a{int(alpha * 100):02d}"
        if r5 and depth == 100 and alpha != 0.5:
            continue
        smoothing = ((30, 60) if alpha == 0.5 else (60,)) if r5 else RRF_SMOOTHING
        for k in smoothing:
            configs.append(
                Configuration(
                    f"{suffix}_rrf_k{k}", "rrf", depth, sparse_id, dense_id, pair_id, alpha, k
                )
            )
        configs.append(
            Configuration(f"{suffix}_score", "score", depth, sparse_id, dense_id, pair_id, alpha)
        )
    expected_rrf, expected_score = (60, 42) if r5 else (240, 60)
    if (
        sum(c.method == "rrf" for c in configs) != expected_rrf
        or sum(c.method == "score" for c in configs) != expected_score
        or len({c.config_id for c in configs}) != expected_rrf + expected_score
    ):
        raise RuntimeError("Unexpected fusion grid counts or duplicate configuration IDs.")

    for column, family in enumerate(("sparse", "dense")):
        source_ids = dict.fromkeys(pair[column] for pair in pairs.values())
        for source_id, depth in product(source_ids, SOURCE_DEPTHS):
            configs.append(
                Configuration(
                    f"{source_id}_l{depth}",
                    "baseline",
                    depth,
                    sparse_config_id=source_id if family == "sparse" else None,
                    dense_config_id=source_id if family == "dense" else None,
                )
            )
    return configs


def _prefix(ranking: Ranking, depth: int) -> Ranking:
    ids, scores = ranking
    return ids[:depth], scores[:depth]


def _hybrid_pool_stats(
    pair_id: str, depth: int, query_id: int, sparse: Ranking, dense: Ranking, qrels: QueryQrels
) -> dict:
    sparse_ids, dense_ids = set(sparse[0]), set(dense[0])
    sparse_only = sparse_ids - dense_ids
    dense_only = dense_ids - sparse_ids
    intersection = len(sparse_ids & dense_ids)
    union = len(sparse_ids) + len(dense_ids) - intersection
    strict = get_relevant_ids(qrels, min_grade=2)
    broad = get_relevant_ids(qrels, min_grade=1)
    return {
        "pair_id": pair_id,
        "source_depth": depth,
        "query_id": query_id,
        "sparse_size": len(sparse_ids),
        "dense_size": len(dense_ids),
        "intersection_size": intersection,
        "union_size": union,
        "jaccard_overlap": intersection / union if union else None,
        "fused_size": min(union, MAX_DEPTH),
        "sparse_only_strict": len(sparse_only & strict),
        "dense_only_strict": len(dense_only & strict),
        "sparse_only_broad": len(sparse_only & broad),
        "dense_only_broad": len(dense_only & broad),
    }


_POOL_COLUMNS = [
    "pair_id",
    "source_depth",
    "query_id",
    "sparse_size",
    "dense_size",
    "intersection_size",
    "union_size",
    "jaccard_overlap",
    "fused_size",
    "sparse_only_strict",
    "dense_only_strict",
    "sparse_only_broad",
    "dense_only_broad",
]


def _combine(config: Configuration, sparse: Ranking, dense: Ranking) -> Ranking:
    if config.method == "rrf":
        return reciprocal_rank_fusion(
            sparse, dense, alpha=config.alpha, k=config.rrf_k, top_k=MAX_DEPTH
        )
    return weighted_score_fusion(sparse, dense, alpha=config.alpha, top_k=MAX_DEPTH)


def _rankings_sha256(rankings: dict[int, Ranking]) -> str:
    """Identify validated rankings independently of CSV spelling or row interleaving."""
    digest = sha256()
    for query_id in sorted(rankings):
        ids, scores = rankings[query_id]
        digest.update(pack("<qQ", query_id, len(ids)))
        digest.update(ids.astype("<i8", copy=False).tobytes())
        digest.update(scores.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def run_experiment(
    *,
    configs_dir: Path,
    results_dir: Path,
    data_dir: Path,
    splits_dir: Path,
    output_dir: Path,
    config_ids: tuple[str, ...] = (),
    export_ids: tuple[str, ...] = (),
    r5: bool = False,
    sparse_results_dir: Path | None = None,
) -> None:
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    grid = build_configurations(r5=True) if r5 else build_configurations()
    selected = set(config_ids) or {config.config_id for config in grid}
    exports = set(export_ids)
    unknown = selected - {config.config_id for config in grid}
    if unknown:
        raise ValueError(f"Unknown configuration IDs: {sorted(unknown)}")
    if exports - selected:
        raise ValueError(f"Prediction exports must be evaluated: {sorted(exports - selected)}")
    configs = [config for config in grid if config.config_id in selected]

    source_options = {"pairs": R5_PAIRS, "sparse_results_dir": sparse_results_dir} if r5 else {}
    inputs = load_hybrid_inputs(
        configs_dir=configs_dir, results_dir=results_dir, data_dir=data_dir, splits_dir=splits_dir,
        **source_options,
    )
    query_ids = sorted(inputs.qrels)
    manifest = {
        "schema_version": 1,
        "evaluation": HYBRID_EVALUATION,
        "dataset": inputs.dataset,
        "validation_query_ids": query_ids,
        "source_runs": {
            config_id: {
                **source,
                "rankings_sha256": _rankings_sha256(inputs.sources[config_id]),
            }
            for config_id, source in inputs.source_runs.items()
        },
        "ranking_digest_encoding": "sorted query ID, length, IDs, scores (little-endian 64-bit)",
        "configuration_counts": {
            method: sum(config.method == method for config in configs)
            for method in ("rrf", "score", "baseline")
        },
        "prediction_exports": sorted(exports),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "code_sha256": {
                path.name: fingerprint(path)
                for path in (
                    Path(__file__),
                    Path(fusion.__file__),
                    Path(hybrid_artifacts.__file__),
                    Path(evaluator.__file__),
                    Path(aggregation.__file__),
                )
            },
        },
    }

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp:
        staging = Path(temp)
        pd.DataFrame([asdict(config) for config in configs]).astype({"rrf_k": "Int64"}).to_csv(
            staging / "configurations.csv", index=False
        )
        pool_stats = []
        recorded_pools = set()
        for index, config in enumerate(configs):
            rankings = {}
            pool_key = (config.pair_id, config.source_depth)
            if config.pair_id is None:
                source = inputs.sources[config.sparse_config_id or config.dense_config_id]
                rankings = {
                    query_id: _prefix(source[query_id], config.source_depth)
                    for query_id in query_ids
                }
            else:
                sparse_source = inputs.sources[config.sparse_config_id]
                dense_source = inputs.sources[config.dense_config_id]
                for query_id in query_ids:
                    sparse = _prefix(sparse_source[query_id], config.source_depth)
                    dense = _prefix(dense_source[query_id], config.source_depth)
                    if pool_key not in recorded_pools:
                        pool_stats.append(
                            _hybrid_pool_stats(
                                config.pair_id,
                                config.source_depth,
                                query_id,
                                sparse,
                                dense,
                                inputs.qrels[query_id],
                            )
                        )
                    ranking = _combine(config, sparse, dense)
                    if not np.isfinite(ranking[1]).all():
                        raise ValueError(
                            f"{config.config_id}, query {query_id}: nonfinite fused score."
                        )
                    rankings[query_id] = ranking
                recorded_pools.add(pool_key)

            metrics = evaluate_retrieval(
                {query_id: ids.tolist() for query_id, (ids, _) in rankings.items()},
                inputs.validation,
                inputs.qrels,
                inputs.catalog_ids,
                config.config_id,
                retrieval_depth=MAX_DEPTH,
                retrieval_cutoffs=HYBRID_EVALUATION["retrieval_cutoffs"],
                ranking_cutoffs=HYBRID_EVALUATION["ranking_cutoffs"],
                pool_sizes=HYBRID_EVALUATION["pool_sizes"],
            )
            for filename, frame in (
                ("per_query_metrics.csv", metrics),
                ("metrics_summary.csv", aggregate_metrics(metrics)),
            ):
                frame.to_csv(staging / filename, index=False, mode="a", header=index == 0)
            if config.config_id in exports:
                _export_predictions(staging, config.config_id, rankings)

        pd.DataFrame(pool_stats, columns=_POOL_COLUMNS).to_csv(
            staging / "candidate_pool_stats.csv", index=False
        )
        (staging / "run_manifest.json").write_text(
            json.dumps(manifest, indent=4, allow_nan=False) + "\n", encoding="utf-8"
        )
        if output_dir.exists():
            raise FileExistsError(f"Output directory already exists: {output_dir}")
        staging.rename(output_dir)


def _export_predictions(staging: Path, config_id: str, rankings: dict[int, Ranking]) -> None:
    directory = staging / "predictions"
    directory.mkdir(exist_ok=True)
    with (directory / f"{config_id}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["query_id", "product_id", "rank", "score"])
        for query_id, (ids, scores) in rankings.items():
            writer.writerows(
                (query_id, product_id, rank, score)
                for rank, (product_id, score) in enumerate(zip(ids, scores, strict=True), start=1)
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs-dir", type=Path, default=PROJECT_ROOT / "configs")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/raw/wands")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data/splits")
    parser.add_argument(
        "--output-dir", type=Path
    )
    parser.add_argument("--r5", action="store_true", help="Run the bounded Q0 R5 fusion grid.")
    parser.add_argument("--sparse-results-dir", type=Path, help="Override the R5 sparse source root.")
    parser.add_argument("--config-id", action="append", default=[], help="Evaluate only this ID.")
    parser.add_argument(
        "--export-predictions",
        action="append",
        default=[],
        metavar="CONFIG_ID",
        help="Save the ranking for this evaluated configuration.",
    )
    args = parser.parse_args()
    default_output = "r5_validation" if args.r5 else "validation"
    output = args.output_dir or PROJECT_ROOT / "results/hybrid" / default_output
    if args.sparse_results_dir and not args.r5:
        parser.error("--sparse-results-dir requires --r5.")
    run_experiment(
        configs_dir=args.configs_dir,
        results_dir=args.results_dir,
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
        output_dir=output,
        config_ids=tuple(args.config_id),
        export_ids=tuple(args.export_predictions),
        r5=args.r5,
        sparse_results_dir=args.sparse_results_dir,
    )
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
