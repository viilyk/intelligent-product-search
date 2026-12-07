"""Evaluate R6.4 fusion from frozen validation pools and saved pretrained logits."""

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from intelligent_product_search.evaluation.aggregation import aggregate_metrics
from intelligent_product_search.evaluation.evaluator import evaluate_ranking
from intelligent_product_search.evaluation.metrics import idcg_at_k
from intelligent_product_search.evaluation.relevance import build_qrels, relevance_gain
from intelligent_product_search.retrieval.fusion import (
    _min_max_normalize,
    reciprocal_rank_fusion,
    weighted_score_fusion,
)

ROOT = Path(__file__).resolve().parents[1] / "results/reranking"
CUTOFFS = (5, 10, 20)
MODELS = {
    "r61-results": ("CE1", "CE2", "CE3"),
    "r62-results": ("CE-R1", "CE-R2", "CE-R3"),
    "r6-size-results": ("CE-R4", "CE-R5"),
}
SCALE_REVISIONS = {
    "CE-R6": "025501c4e0f9bbeb4c5b198318e0089ff061cc14",
    "CE-R7": "5dca36282a5d85f368d2544002513a29159b4c9e",
}
WEIGHT_STEPS = np.arange(11)
METHODS = (("linear", None), *(("rrf", k) for k in (10, 30, 60)))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_inputs(scale_results=None):
    frozen = ROOT / "r6_validation_pools"
    manifest_bytes = (frozen / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    with ZipFile(ROOT / "r61-input.zip") as archive:
        checksums = archive.read("checksums.json")
        assert sha(manifest_bytes) == json.loads(checksums)["pools/manifest.json"]
        for name in ("queries.json", "labels.csv", "catalog_ids.json"):
            assert sha(archive.read(name)) == json.loads(checksums)[name]
        queries = pd.DataFrame(json.loads(archive.read("queries.json")))
        labels = pd.read_csv(BytesIO(archive.read("labels.csv")))
        catalog = set(json.loads(archive.read("catalog_ids.json")))
    qids = manifest["validation_query_ids"]
    assert queries["split"].eq("validation").all() and set(queries["query_id"]) == set(qids)
    assert set(labels["query_id"]) <= set(qids)
    qrels = {**dict.fromkeys(qids, {}), **build_qrels(labels)}
    pools = {}
    for provider in manifest["providers"]:
        name = provider["configuration"]["config_id"]
        for budget, spec in provider["pools"].items():
            path = frozen / spec["path"]
            assert sha(path.read_bytes()) == spec["sha256"]
            rows = pd.read_csv(path, float_precision="round_trip")
            assert set(rows["query_id"]) <= set(qids)
            assert len(rows) == spec["n_candidates"] and np.isfinite(rows["score"]).all()
            by_query = {qid: group.sort_values("rank") for qid, group in rows.groupby("query_id")}
            pools[name, int(budget)] = by_query
    union = {(int(qid), int(pid)) for (_, budget), pool in pools.items() if budget == 100
             for qid, group in pool.items() for pid in group["product_id"]}
    control_spec = manifest["no_reranking_metrics"]
    control_path = frozen / control_spec["path"]
    assert sha(control_path.read_bytes()) == control_spec["sha256"]
    controls = pd.read_csv(control_path).set_index(["config_id", "budget", "metric", "k"])
    scores, references, provenance = {}, {}, {}
    sources = ({scale_results: tuple(SCALE_REVISIONS)} if scale_results is not None
               else {ROOT / folder: models for folder, models in MODELS.items()})
    for path, models in sources.items():
        config = json.loads((path / "config.json").read_bytes())
        assert config["pool_manifest_sha256"] == sha(manifest_bytes)
        assert config["dataset_fingerprints"] == manifest["dataset_fingerprints"]
        runs = json.loads((path / "runs.json").read_bytes())
        if scale_results is not None:
            expected_rep = {"id": "F5/R1", "include_feature_keys": True,
                            "fields": ["product_name", "product_description", "product_features"]}
            assert (config["split"], config["query_representation"], config["max_length"], config["budgets"]) == (
                "validation", "Q0", 256, [50, 100],
            )
            assert set(runs) == SCALE_REVISIONS.keys()
            assert config["representation"] == dict.fromkeys(SCALE_REVISIONS, expected_rep)
        comparison = pd.read_csv(path / "comparison.csv", float_precision="round_trip")
        for model in models:
            run = runs[model]
            if scale_results is not None:
                assert run["revision"] == SCALE_REVISIONS[model]
                if run["status"] != "scored":
                    print(f"Skipping {model}: {run.get('blocker', run['status'])}")
                    continue
            assert run["status"] == "scored"
            score_path = path / run["pair_scores"]
            data = pd.read_csv(score_path, float_precision="round_trip")
            model_scores = {(q, p): s for q, p, s in data[["query_id", "product_id", "score"]].itertuples(
                index=False, name=None,
            )}
            assert len(data) == len(union) and model_scores.keys() == union
            assert np.isfinite(data["score"]).all()
            scores[model] = model_scores
            references[model] = comparison.loc[comparison["model"].eq(model)].set_index(["provider", "budget"])
            provenance[model] = {"revision": run["revision"], "checkpoint": run["checkpoint"],
                                 "score_path": str(score_path.relative_to(ROOT) if score_path.is_relative_to(ROOT) else score_path), "sha256": sha(score_path.read_bytes())}
    assert scores, "No completed pretrained score files."
    return qids, queries, qrels, catalog, pools, controls, scores, references, {
        "pool_manifest_sha256": sha(manifest_bytes), "input_checksums_sha256": sha(checksums),
        "dataset_fingerprints": manifest["dataset_fingerprints"], "models": provenance,
    }


def pool_arrays(pool, qids, budget, qrels):
    # A sentinel follows every valid product under all sorts, including short and empty lists.
    pids = np.full((len(qids), budget), np.iinfo(np.int64).max)
    retrieval = np.zeros_like(pids, dtype=np.float64)
    gains = np.zeros_like(pids)
    judged = np.zeros_like(pids, dtype=bool)
    ideal = np.empty((len(qids), len(CUTOFFS)))
    pool_ideal = np.empty_like(ideal)
    lengths = np.zeros(len(qids), dtype=int)
    full_ranks = {}
    for i, qid in enumerate(qids):
        grades = qrels[qid]
        ideal[i] = [idcg_at_k(grades.values(), k) for k in CUTOFFS]
        group = pool.get(qid)
        ids = [] if group is None else group["product_id"].tolist()
        n = len(ids)
        assert n <= budget and len(set(ids)) == n
        full_ranks[qid] = ids
        lengths[i] = n
        pids[i, :n] = ids
        relevant = [grades.get(pid, 0) for pid in ids]
        pool_ideal[i] = [idcg_at_k(relevant, k) for k in CUTOFFS]
        gains[i, :n] = [relevance_gain(g) for g in relevant]
        judged[i, :n] = [pid in grades for pid in ids]
        if n:
            assert group["rank"].tolist() == list(range(1, n + 1))
            retrieval[i, :n] = group["score"]
    return pids, retrieval, gains, judged, ideal, pool_ideal, lengths, full_ranks


def normalize(values, lengths):
    return np.array([np.pad(_min_max_normalize(row[:n]), (0, len(row) - n))
                     for row, n in zip(values, lengths, strict=True)])


def ordering(values, pids, valid):
    scores = np.where(valid, values, -np.inf)
    return np.lexsort((np.broadcast_to(pids, scores.shape), -scores), axis=-1)


def blend(left, right, steps, method):
    retrieval_weight, ce_weight = (10 - steps) / 10, steps / 10
    if method == "linear":
        return retrieval_weight * left + ce_weight * right
    return retrieval_weight / left + ce_weight / right


def metrics(orders, gains, judged, ideal, pool_ideal):
    top = orders[..., :max(CUTOFFS)]
    sorted_gains = np.take_along_axis(np.broadcast_to(gains, orders.shape), top, axis=-1)
    sorted_judged = np.take_along_axis(np.broadcast_to(judged, orders.shape), top, axis=-1)
    discounts = 1 / np.log2(np.arange(2, max(CUTOFFS) + 2))
    dcg = np.cumsum(sorted_gains * discounts, axis=-1)[..., np.array(CUTOFFS) - 1]
    result = {}
    for name, numerator, denominator in (
        ("full_ndcg", dcg, ideal), ("pool_ndcg", dcg, pool_ideal), ("oracle_ndcg", pool_ideal, ideal),
    ):
        value = np.divide(numerator, denominator, where=denominator > 0,
                          out=np.full_like(numerator, np.nan))
        for i, k in enumerate(CUTOFFS):
            result[f"{name}@{k}"] = np.nanmean(value[..., i], axis=-1)
    for k in CUTOFFS:
        result[f"judged@{k}"] = sorted_judged[..., :k].sum(axis=-1).mean(axis=-1) / k
    return result


def detail_metrics(predictions, pool, queries, qrels, catalog, config_id, budget):
    detail = evaluate_ranking(predictions, pool, queries, qrels, catalog, config_id,
                              pool_size=budget, ranking_depth=budget, ranking_cutoffs=CUTOFFS)
    agg = aggregate_metrics(detail)
    names = {"ndcg_full": "full_ndcg", "ndcg_pool": "pool_ndcg", "ndcg_oracle": "oracle_ndcg", "judged": "judged"}
    return detail, {f"{names[r.metric]}@{r.k}": r.mean for r in agg.itertuples(index=False)}


def run(output, scale_results=None):
    start = perf_counter()
    qids, queries, qrels, catalog, pools, controls, models, references, provenance = load_inputs(scale_results)
    results, shortlist_cache = [], {}
    for (provider, budget), pool in pools.items():
        pids, retrieval, gains, judged, ideal, pool_ideal, lengths, frozen = pool_arrays(pool, qids, budget, qrels)
        valid = np.arange(budget) < lengths[:, None]
        if budget == 50:
            top100 = pools[provider, 100]
            for qid, ids in frozen.items():
                expected = top100[qid]["product_id"].iloc[:50].tolist() if qid in top100 else []
                assert ids == expected
        retrieval_order = ordering(retrieval, pids, valid)
        assert np.array_equal(retrieval_order, np.broadcast_to(np.arange(budget), pids.shape))
        retrieval_norm = normalize(retrieval, lengths)
        base = metrics(retrieval_order, gains, judged, ideal, pool_ideal)
        for k in CUTOFFS:
            assert np.isclose(base[f"full_ndcg@{k}"], controls.loc[(provider, budget, "ndcg_full", k), "mean"], atol=1e-12, rtol=0)
        _, canonical = detail_metrics(frozen, frozen, queries, qrels, catalog, "retrieval_only", budget)
        assert all(np.isclose(v, canonical[k], atol=1e-12, rtol=0) for k, v in base.items())
        control_id = f"{provider}__{budget}__retrieval_only"
        results.append({"config_id": control_id, "provider": provider, "budget": budget, "method": "retrieval_only",
                        "ce_weight": 0.0, **base, "delta_vs_retrieval": 0.0})
        for model, cache in models.items():
            logits = np.zeros_like(retrieval)
            for i, (qid, n) in enumerate(zip(qids, lengths, strict=True)):
                logits[i, :n] = [cache[qid, pid] for pid in pids[i, :n]]
            ce_order = ordering(logits, pids, valid)
            ce_norm = normalize(logits, lengths)
            ce_ranks = np.argsort(ce_order, axis=-1) + 1
            ce = metrics(ce_order, gains, judged, ideal, pool_ideal)
            for key, value in ce.items():
                if key in references[model]:
                    assert np.isclose(value, references[model].loc[(provider, budget), key], atol=1e-12, rtol=0)
            prefix = f"{provider}__{budget}__{model}"
            results.append({"config_id": f"{prefix}__ce_only", "provider": provider, "budget": budget,
                            "model": model, "method": "ce_only", "ce_weight": 1.0, **ce,
                            "delta_vs_retrieval": ce["full_ndcg@10"] - base["full_ndcg@10"], "delta_vs_ce": 0.0})
            for method, k in METHODS:
                if method == "linear":
                    left, right = retrieval_norm, ce_norm
                else:
                    left, right = k + np.arange(1, budget + 1), k + ce_ranks
                values = blend(left, right, WEIGHT_STEPS[:, None, None], method)
                orders = ordering(values, pids, valid)
                assert np.array_equal(orders[0], retrieval_order) and np.array_equal(orders[-1], ce_order)
                # Cross-check the vectorized formulation against shared retrieval fusion at a representative pool.
                i = int(np.argmax(lengths))
                n = lengths[i]
                for ix in (0, 5, 10):
                    left_rank = (pids[i, :n], retrieval[i, :n])
                    idx = ce_order[i, :n]
                    right_rank = (pids[i, idx], logits[i, idx])
                    kwargs = {"alpha": (10 - ix) / 10, "top_k": n}
                    fused = (weighted_score_fusion(left_rank, right_rank, **kwargs) if k is None
                             else reciprocal_rank_fusion(left_rank, right_rank, k=k, **kwargs))
                    assert np.array_equal(fused[0], pids[i, orders[ix, i, :n]])
                means = metrics(orders, gains, judged, ideal, pool_ideal)
                for w in range(1, 10):
                    config_id = f"{prefix}__{method}{k or ''}__w{w}"
                    row = {metric: mean[w] if np.ndim(mean) else mean for metric, mean in means.items()}
                    primary = row["full_ndcg@10"]
                    results.append({"config_id": config_id, "provider": provider, "budget": budget,
                                    "model": model, "method": method, "k": k, "ce_weight": w / 10, **row,
                                    "delta_vs_retrieval": primary - base["full_ndcg@10"], "delta_vs_ce": primary - ce["full_ndcg@10"]})
                shortlist_cache[provider, budget, model, method, k] = (left, right, pids, valid, lengths, frozen)

    table = pd.DataFrame(results).sort_values(["full_ndcg@10", "config_id"], ascending=[False, True])
    fused = table.loc[table["method"].isin(["linear", "rrf"])]
    assert len(fused) == len(pools) * len(models) * len(METHODS) * 9
    assert len(table) == len(fused) + len(pools) * (1 + len(models))
    if scale_results is not None:
        previous = ROOT / "r64-fusion/aggregate_results.csv"
        best_global = pd.read_csv(previous, usecols=["full_ndcg@10"], float_precision="round_trip")["full_ndcg@10"].max()
        assert round(best_global, 4) == 0.7621
    else:
        best_global = table.loc[table["method"].eq("ce_only"), "full_ndcg@10"].max()
        assert round(best_global, 4) == 0.7483
    table["delta_vs_previous_global_best"] = table["full_ndcg@10"] - best_global
    fused = table.loc[fused.index]

    table.to_csv(output / "aggregate_results.csv", index=False)
    top = fused.head(10)
    top.to_csv(output / "top10.csv", index=False)
    shortlist = output / "shortlist"
    shortlist.mkdir()
    for rank, (_, row) in enumerate(top.head(5).iterrows(), 1):
        k = None if pd.isna(row["k"]) else int(row["k"])
        left, right, pids, valid, lengths, frozen = shortlist_cache[row["provider"], row["budget"], row["model"], row["method"], k]
        w = round(row["ce_weight"] * 10)
        values = blend(left, right, w, row["method"])
        ordered = ordering(values, pids, valid)
        predictions = {qid: pids[i, ordered[i, :n]].tolist() for i, (qid, n) in enumerate(zip(qids, lengths, strict=True))}
        detail, canonical = detail_metrics(predictions, frozen, queries, qrels, catalog, row["config_id"], row["budget"])
        assert all(np.isclose(row[key], value, atol=1e-12, rtol=0) for key, value in canonical.items())
        path = shortlist / f"{rank:02d}"
        path.mkdir()
        (path / "config.json").write_text(json.dumps({key: value for key, value in row.to_dict().items()
                                                     if not pd.isna(value)}, indent=2) + "\n")
        detail.to_csv(path / "query_metrics.csv", index=False)
        pd.DataFrame(
            [(qid, int(pids[i, j]), rank, values[i, j]) for i, qid in enumerate(qids)
             for rank, j in enumerate(ordered[i, :lengths[i]], 1)],
            columns=["query_id", "product_id", "rank", "score"],
        ).to_csv(path / "rankings.csv", index=False)

    summary = {**provenance, "split": "validation", "candidate_budgets": [50, 100],
               "ce_weights": (WEIGHT_STEPS / 10).tolist(), "rrf_k": [10, 30, 60],
               "constant_score_normalization": 1.0, "tie_break": "ascending product ID",
               "previous_global_best_full_ndcg@10": float(best_global),
               "fusion_count": len(fused), "control_count": len(table) - len(fused),
               "endpoint_order_checks": 2 * len(pools) * len(models) * len(METHODS),
               "elapsed_seconds": perf_counter() - start}
    (output / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    columns = ["provider", "budget", "model", "method", "k", "ce_weight", "full_ndcg@10",
               "delta_vs_retrieval", "delta_vs_ce", "delta_vs_previous_global_best"]
    for frame in (top, fused.drop_duplicates("method"), fused.drop_duplicates("provider")):
        print(frame[columns].to_string(index=False))
    print(f"Execution time: {summary['elapsed_seconds']:.2f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale-results", type=Path, help="Extracted R6-scale result directory.")
    args = parser.parse_args()
    destination = ROOT / ("r6-scale-fusion" if args.scale_results else "r64-fusion")
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=ROOT, prefix=".r64-") as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        run(staging, args.scale_results.resolve() if args.scale_results else None)
        staging.rename(destination)
