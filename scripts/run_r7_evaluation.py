"""Freeze and prepare R7 candidates, then evaluate an imported Kaggle score archive."""

import argparse
import ast
import json
import platform
import shutil
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from intelligent_product_search.data import clean_relevance_labels, fingerprint, load_query_splits
from intelligent_product_search.evaluation.aggregation import aggregate_metrics
from intelligent_product_search.evaluation.evaluator import evaluate_ranking, evaluate_retrieval
from intelligent_product_search.evaluation.relevance import build_qrels
from intelligent_product_search.evaluation.statistics import paired_group_bootstrap_ci
from intelligent_product_search.preprocessing.query import build_query_text
from intelligent_product_search.preprocessing.representation import REPRESENTATION_FIELDS, build_product_text
from intelligent_product_search.retrieval.dense_config import catalog_cache_identity
from intelligent_product_search.retrieval.fusion import _min_max_normalize
from prepare_train_retrieval import build_retriever, read_json, write_json
from run_hybrid import Configuration, _combine
from run_r64_fusion import blend

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "final_evaluation/r7"
RAW = ROOT / "data/raw/wands"
SPLITS = ROOT / "data/splits"
RERANK = RESULTS / "reranking"
H2 = "h2_l500_a50_rrf_k60"
AWARE = "r5-aware-d3_l200_a50_rrf_k30"
S4 = "s4_f5-c_v_k1.5_b0.25"
D3 = "d3_e5_f5"
CUTOFFS = [5, 10, 20]
RETRIEVAL_CUTOFFS = [50, 100]


def one_row(path, expected, **filters):
    data = pd.read_csv(path, float_precision="round_trip")
    for key, value in filters.items():
        data = data.loc[data[key].eq(value)]
    assert len(data) == 1, (path, filters)
    row = data.iloc[0].dropna().to_dict()
    value = row.get("full_ndcg@10", row.get("mean"))
    assert round(value, 4) == expected, (path, expected, value)
    return row, {"path": str(path.relative_to(ROOT)), "sha256": fingerprint(path), "row": row}


def freeze():
    frozen_path = RERANK / "r6_validation_pools/manifest.json"
    frozen = read_json(frozen_path)
    providers = {p["configuration"]["config_id"]: p for p in frozen["providers"]}
    fingerprints = frozen["dataset_fingerprints"]
    # The judgment fingerprint is inherited here. Candidate generation never opens label.csv.
    splits = load_query_splits(SPLITS)
    test = splits.loc[splits["split"].eq("test")].sort_values("query_id")
    assert len(test) == 95 and test["query_id"].is_unique and test["query_group_id"].is_unique
    assert set(test["query_id"]).isdisjoint(frozen["validation_query_ids"])
    for folder, files in ((RAW, ("product.csv", "query.csv")), (SPLITS, ("query_splits.csv", "split_config.json"))):
        for name in files:
            assert fingerprint(folder / name) == fingerprints[name]

    retrieval_configs = {}
    for provider in (H2, AWARE):
        record = providers[provider]
        settings = {**record["configuration"]}
        settings["source_depth"] = int(settings["source_depth"])
        settings["rrf_k"] = int(settings["rrf_k"])
        settings["alpha"] = float(settings["alpha"])
        retrieval_configs[provider] = {
            "configuration": settings,
            "sources": [settings["sparse_config_id"], settings["dense_config_id"]],
            "source_configs": {key: value["config"] for key, value in record["sources"].items()},
            "output_depth": 500 if provider == H2 else 100,
            "validation_source_manifest": record["source_manifest"],
        }
    for key, provider in ((S4, AWARE), (D3, AWARE)):
        source = retrieval_configs[provider]["source_configs"][key]
        depth = source["evaluation"]["retrieval_depth"]
        retrieval_configs[key] = {"configuration": source, "sources": [key],
                                  "source_configs": {key: source}, "output_depth": depth}

    pipelines = {}
    for key, expected, source in (
        (S4, 0.6736, ROOT / f"artifacts/r1_r2_readiness/selected_s4/{S4}/aggregate_metrics.csv"),
        (D3, 0.7195, RESULTS / f"dense/{D3}/aggregate_metrics.csv"),
        (H2, 0.7331, RESULTS / "hybrid/validation/metrics_summary.csv"),
    ):
        _, record = one_row(source, expected, config_id=key, split="validation", metric="ndcg_full", k=10)
        pipelines[key] = {"provider": key, "budget": retrieval_configs[key]["output_depth"],
                          "method": "retrieval_only", "validation": record}
    row, record = one_row(RERANK / "r6-size-results/comparison.csv", 0.7483, model="CE-R4", provider=AWARE, budget=50)
    pipelines["ce_r4_only_50"] = {"provider": row["provider"], "budget": int(row["budget"]),
                                  "model": row["model"], "method": "ce_only", "validation": record}
    for model, provider, budget, expected, method, weight, k, folder in (
        ("CE-R4", AWARE, 50, 0.7597, "rrf", .6, 60, "r64-fusion"),
        ("CE-R4", AWARE, 100, 0.7621, "rrf", .4, 60, "r64-fusion"),
        ("CE-R7", H2, 50, 0.7655, "linear", .7, None, "r6-scale-fusion"),
        ("CE-R7", H2, 100, 0.7662, "rrf", .4, 60, "r6-scale-fusion"),
    ):
        filters = {"model": model, "provider": provider, "budget": budget, "method": method, "ce_weight": weight}
        if k is not None:
            filters["k"] = k
        row, record = one_row(RERANK / folder / "aggregate_results.csv", expected, **filters)
        pipelines[f"{model.lower().replace('-', '_')}_fusion_{budget}"] = {
            "model": row["model"], "provider": row["provider"], "budget": int(row["budget"]),
            "method": row["method"], "ce_weight": row["ce_weight"], "k": k, "validation": record,
        }

    rerankers = {}
    for model, folder, batch_size in (("CE-R4", "r6-size-results", 32), ("CE-R7", "r6-scale-results", 8)):
        path = RERANK / folder / "runs.json"
        run = read_json(path)[model]
        saved_config = read_json(path.parent / "config.json")
        assert saved_config["dataset_fingerprints"] == fingerprints
        assert run["max_length"] == 256 and run["representation"]["id"] == "F5/R1"
        assert saved_config["query_representation"] == "Q0"
        rerankers[model] = {
            **{key: run[key] for key in ("checkpoint", "revision", "tokenizer_sha256", "weights_sha256", "attention",
                                         "representation", "max_length")},
            "batch_size": batch_size, "validation_run_path": str(path.relative_to(ROOT)),
            "validation_run_sha256": fingerprint(path), "software": saved_config["software"],
        }

    assert all(c["output_depth"] >= 100 for c in retrieval_configs.values())
    best = "ce_r7_fusion_100"
    return {
        "stage": "R7", "split": "test", "test_queries": len(test), "catalog_size": 42994,
        "test_query_ids": test["query_id"].tolist(), "dataset_fingerprints": fingerprints,
        "validation_pool_manifest_sha256": fingerprint(frozen_path),
        "retrieval": retrieval_configs, "rerankers": rerankers, "pipelines": pipelines,
        "selected_best_quality": best, "selection_metric": "ndcg_full@10",
        "truncation": "only_second/right", "query_representation": "Q0",
        "candidate_diagnostics_at": RETRIEVAL_CUTOFFS, "ranking_cutoffs": CUTOFFS,
        "fusion_tie_break": "ascending product ID",
        "bootstrap": {"n_resamples": 10000, "confidence_level": 0.95, "seed": 42,
                      "unit": "query_group_id", "metric": "ndcg_full", "k": 10,
                      "comparisons": [[key, best] for key in pipelines if key != best]
                      + [["ce_r4_only_50", "ce_r4_fusion_50"]]},
    }


def save_ranks(path, rankings):
    pd.DataFrame(
        [(qid, int(pid), rank, float(score)) for qid, (ids, scores) in rankings.items()
         for rank, (pid, score) in enumerate(zip(ids, scores, strict=True), 1)],
        columns=["query_id", "product_id", "rank", "score"],
    ).to_csv(path, index=False)


def read_ranks(path, qids, depth):
    rows = pd.read_csv(path, float_precision="round_trip").sort_values(["query_id", "rank"])
    assert set(rows["query_id"]) <= set(qids) and np.isfinite(rows["score"]).all()
    result = {qid: (np.array([], dtype=int), np.array([], dtype=float)) for qid in qids}
    for qid, group in rows.groupby("query_id"):
        assert group["rank"].tolist() == list(range(1, len(group) + 1))
        assert group["product_id"].is_unique and len(group) <= depth
        result[qid] = (group["product_id"].to_numpy(), group["score"].to_numpy())
    return result


def requested_pairs(manifest, rankings):
    pairs = {key: set() for key in manifest["rerankers"]}
    for pipeline in manifest["pipelines"].values():
        if "model" in pipeline:
            pairs[pipeline["model"]].update(
                (qid, int(pid)) for qid, (ids, _) in rankings[pipeline["provider"]].items()
                for pid in ids[:pipeline["budget"]]
            )
    return pairs


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / "evaluation_manifest.json"
    manifest = freeze()
    if lock.exists():
        assert read_json(lock) == manifest, "Frozen evaluation manifest differs."
    else:
        write_json(lock, manifest)

    local = OUTPUT / "prepared"
    archive_base = OUTPUT / "r7-input"
    if local.exists() or archive_base.with_suffix(".zip").exists():
        raise FileExistsError("R7 candidates or transfer bundle already exist.")

    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    products = pd.read_csv(RAW / "product.csv", sep="\t")
    qids = manifest["test_query_ids"]
    assert len(products) == manifest["catalog_size"] and products["product_id"].is_unique
    queries = pd.read_csv(RAW / "query.csv", sep="\t", usecols=["query_id", "query"])
    queries = queries.loc[queries["query_id"].isin(qids)].sort_values("query_id")
    assert queries["query_id"].tolist() == qids
    texts = {qid: build_query_text({"query": text}) for qid, text in queries.itertuples(index=False, name=None)}

    configs = {k: v for r in manifest["retrieval"].values() for k, v in r["source_configs"].items()}
    cache_meta, branches = {}, {}
    for key, config in configs.items():
        depth = max(r["configuration"].get("source_depth", r["output_depth"])
                    for r in manifest["retrieval"].values() if key in r["sources"])
        path = RESULTS / "dense/catalog_indexes" / key
        identity = None
        if config["method"] == "dense":
            identity = catalog_cache_identity(config, manifest["dataset_fingerprints"]["product.csv"])
            cache_meta[key] = {"path": str(path.relative_to(ROOT)), "metadata_sha256": fingerprint(path / "metadata.json"),
                               "checksums": read_json(path / "metadata.json")["sha256"]}
        print(f"Preparing {key} at depth {depth}", flush=True)
        retriever = build_retriever(config, products, path, identity)
        branches[key] = {qid: retriever.search(text, k=depth) for qid, text in texts.items()}
        del retriever

    rankings = {}
    for key, r in manifest["retrieval"].items():
        depth = r["output_depth"]
        if len(r["sources"]) == 1:
            rankings[key] = {q: (ids[:depth], scores[:depth]) for q, (ids, scores) in branches[key].items()}
        else:
            conf = Configuration(**r["configuration"])
            sparse, dense = (branches[source] for source in r["sources"])
            rankings[key] = {}
            for q in qids:
                a, b = ((ids[:conf.source_depth], scores[:conf.source_depth]) for ids, scores in (sparse[q], dense[q]))
                ids, scores = _combine(conf, a, b)
                rankings[key][q] = (ids[:depth], scores[:depth])
    pairs = requested_pairs(manifest, rankings)
    union = set().union(*pairs.values())
    wanted = {p for _, p in union}
    fields = REPRESENTATION_FIELDS["F5"]
    serialized = {int(row["product_id"]): build_product_text(row, fields=fields, include_feature_keys=True)
                  for row in products.loc[products["product_id"].isin(wanted)].to_dict("records")}
    assert serialized.keys() == wanted

    with TemporaryDirectory(dir=OUTPUT, prefix=".r7-") as temp:
        staging = Path(temp) / "prepared"
        staging.mkdir()
        (staging / "retrieval").mkdir()
        for key, data in rankings.items():
            save_ranks(staging / "retrieval" / f"{key}.csv", data)
        write_json(staging / "queries.json", texts)
        write_json(staging / "catalog_ids.json", products["product_id"].tolist())
        write_json(staging / "product_text.json", serialized)
        write_json(staging / "pair_requests.json", {key: sorted(items) for key, items in pairs.items()})
        write_json(staging / "retrieval_provenance.json", {
            "evaluation_manifest_sha256": fingerprint(lock), "dense_caches": cache_meta,
            "device": "cpu", "torch_threads": [2, 1], "python": platform.python_version(),
            "software": {k: version(k) for k in ("torch", "transformers", "numpy", "pandas")},
            "runner_sha256": fingerprint(Path(__file__)),
        })

        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for name in ("queries.json", "product_text.json", "pair_requests.json", "retrieval_provenance.json"):
            shutil.copyfile(staging / name, bundle / name)
        shutil.copyfile(lock, bundle / lock.name)
        source_nb = read_json(ROOT / "notebooks/11_cross_encoder_reranking.ipynb")
        blocks = {}
        for cell in source_nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            code = "".join(cell["source"])
            for node in ast.parse(code).body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in {"CrossEncoderScorer", "score_workload"}:
                    blocks[node.name] = ast.get_source_segment(code, node)
        assert len(blocks) == 2
        (bundle / "shared_scoring.py").write_text("\n\n".join(blocks.values()) + "\n")
        write_json(bundle / "checksums.json", {p.name: fingerprint(p) for p in bundle.iterdir() if p.is_file()})
        write_json(staging / "checksums.json", {
            str(p.relative_to(staging)): fingerprint(p) for p in staging.rglob("*") if p.is_file()
        })
        shutil.copyfile(bundle / "checksums.json", staging / "kaggle_input_checksums.json")
        archive = shutil.make_archive(str(Path(temp) / "r7-input"), "zip", bundle)
        staging.rename(local)
        Path(archive).rename(archive_base.with_suffix(".zip"))
    print(f"{len(union):,} unique pairs across models, requested by model: " + str({k: len(v) for k, v in pairs.items()}))
    print(archive_base.with_suffix(".zip"))


def rerank(pipeline, rankings, cache):
    result, candidate_pools = {}, {}
    for qid, (ids, scores) in rankings.items():
        budget = pipeline["budget"]
        ids, scores = ids[:budget], scores[:budget]
        candidate_pools[qid] = ids.tolist()
        logits = np.array([cache[qid, int(pid)] for pid in ids])
        order = np.lexsort((ids, -logits))
        method = pipeline["method"]
        if method == "ce_only":
            result[qid] = ids[order], logits[order]
            continue
        if method == "rrf":
            k = pipeline["k"]
            left, right = k + np.arange(1, len(ids) + 1), k + np.argsort(order) + 1
        else:
            left, right = _min_max_normalize(scores), _min_max_normalize(logits)
        fused = blend(left, right, round(pipeline["ce_weight"] * 10), method)
        order = np.lexsort((ids, -fused))
        result[qid] = ids[order], fused[order]
    return result, candidate_pools


def evaluate(archive):
    lock = OUTPUT / "evaluation_manifest.json"
    manifest = read_json(lock)
    assert manifest == freeze(), "Saved validation configuration or frozen inputs changed."
    prepared = OUTPUT / "prepared"
    for name, digest in read_json(prepared / "checksums.json").items():
        assert fingerprint(prepared / name) == digest
    target = OUTPUT / "evaluation"
    if target.exists():
        raise FileExistsError(target)
    qids = manifest["test_query_ids"]
    rankings = {key: read_ranks(prepared / "retrieval" / f"{key}.csv", qids, r["output_depth"])
                for key, r in manifest["retrieval"].items()}
    pairs = requested_pairs(manifest, rankings)
    scores = {}
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
        run = json.loads(z.read("run.json"))
        assert run["evaluation_manifest_sha256"] == fingerprint(lock)
        assert run["input_checksums_sha256"] == fingerprint(prepared / "kaggle_input_checksums.json")
        for model, settings in manifest["rerankers"].items():
            record = run["models"][model]
            assert record["status"] == "scored" and record["smoke"]["pretrained_head_verified"]
            assert all(record[k] == settings[k] for k in ("checkpoint", "revision", "weights_sha256", "tokenizer_sha256"))
            frame = pd.read_csv(BytesIO(z.read(f"{model}_pair_scores.csv")), float_precision="round_trip")
            scores[model] = {(q, p): s for q, p, s in frame[["query_id", "product_id", "score"]].itertuples(
                index=False, name=None,
            )}
            assert scores[model].keys() == pairs[model] and len(scores[model]) == len(frame)
            assert np.isfinite(frame["score"]).all()

        # Open judgments only after the frozen configuration, candidate artifacts and complete scores match.
        label_path = RAW / "label.csv"
        assert fingerprint(label_path) == manifest["dataset_fingerprints"]["label.csv"]
        labels = pd.read_csv(label_path, sep="\t", usecols=["query_id", "product_id", "label"])
        labels = clean_relevance_labels(labels.loc[labels["query_id"].isin(qids)])
        qrels = {**dict.fromkeys(qids, {}), **build_qrels(labels)}
        catalog = set(read_json(prepared / "catalog_ids.json"))
        queries = load_query_splits(SPLITS).set_index("query_id").loc[qids].reset_index()
        assert queries["split"].eq("test").all()

        with TemporaryDirectory(dir=OUTPUT, prefix=".r7-eval-") as temp:
            staging = Path(temp) / "evaluation"
            staging.mkdir()
            (staging / "rankings").mkdir()
            report_retrieval = []
            for key, provider in manifest["retrieval"].items():
                report_retrieval.append(evaluate_retrieval(
                    {q: ids.tolist() for q, (ids, _) in rankings[key].items()}, queries, qrels, catalog, key,
                    provider["output_depth"], RETRIEVAL_CUTOFFS, CUTOFFS, RETRIEVAL_CUTOFFS,
                ))
            retrieval = pd.concat(report_retrieval, ignore_index=True)
            retrieval.to_csv(staging / "retrieval_query_metrics.csv", index=False)
            aggregate_metrics(retrieval).to_csv(staging / "retrieval_aggregate_metrics.csv", index=False)
            details = []
            for key, pipeline in manifest["pipelines"].items():
                base = rankings[pipeline["provider"]]
                if pipeline["method"] == "retrieval_only":
                    ranked = base
                    membership = {q: ids.tolist() for q, (ids, _) in base.items()}
                else:
                    ranked, membership = rerank(pipeline, base, scores[pipeline["model"]])
                save_ranks(staging / "rankings" / f"{key}.csv", ranked)
                details.append(evaluate_ranking(
                    {q: ids.tolist() for q, (ids, _) in ranked.items()}, membership, queries, qrels, catalog,
                    key, pipeline["budget"], pipeline["budget"], CUTOFFS,
                ))
            detail = pd.concat(details, ignore_index=True)
            detail.to_csv(staging / "query_metrics.csv", index=False)
            aggregate = aggregate_metrics(detail)
            aggregate.to_csv(staging / "aggregate_metrics.csv", index=False)
            bootstrap = manifest["bootstrap"]
            primary = detail.loc[detail["metric"].eq(bootstrap["metric"]) & detail["k"].eq(bootstrap["k"])]
            intervals = []
            for left, right in bootstrap["comparisons"]:
                a = primary.loc[primary["config_id"].eq(left) & primary["eligible"]].set_index("query_id").sort_index()
                b = primary.loc[primary["config_id"].eq(right) & primary["eligible"]].set_index("query_id").sort_index()
                assert a.index.equals(b.index) and a["query_group_id"].equals(b["query_group_id"])
                delta, lo, hi = paired_group_bootstrap_ci(
                    a["value"], b["value"], a["query_group_id"],
                    **{k: bootstrap[k] for k in ("n_resamples", "confidence_level", "seed")},
                )
                intervals.append({"reference": left, "comparison": right, "reference_mean": a["value"].mean(),
                                  "comparison_mean": b["value"].mean(), "delta": delta, "ci95_lower": lo,
                                  "ci95_upper": hi, "eligible_queries": len(a),
                                  "eligible_groups": a["query_group_id"].nunique()})
            pd.DataFrame(intervals).to_csv(staging / "paired_bootstrap.csv", index=False)
            shutil.copyfile(lock, staging / lock.name)
            shutil.copyfile(prepared / "retrieval_provenance.json", staging / "retrieval_provenance.json")
            write_json(staging / "scoring_run.json", run)
            write_json(staging / "provenance.json", {
                "scoring_archive_sha256": fingerprint(archive), "evaluation_manifest_sha256": fingerprint(lock),
                "label_sha256": manifest["dataset_fingerprints"]["label.csv"],
                "runner_sha256": fingerprint(Path(__file__)), "scoring_archive": str(archive),
            })
            staging.rename(target)
    print(aggregate.loc[(aggregate["metric"] == "ndcg_full") & (aggregate["k"] == 10)].to_string(index=False))
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, help="Downloaded R7 score archive. Omit to prepare candidates.")
    args = parser.parse_args()
    evaluate(args.scores) if args.scores else prepare()
