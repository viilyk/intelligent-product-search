"""Generate and verify R4 or R6.3 supervision packs from saved train exports."""

import argparse
import csv
import json
import platform
from collections import Counter
from itertools import product
from math import prod
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from intelligent_product_search.data import fingerprint, load_query_splits

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("Exact", "Partial", "Irrelevant")
SOURCES = ("d3_e5_f5", "s3_bm25_f4_p5b", "s3_bm25_f6_v_p5b", "d4_e5_f6", "d1_minilm_f1")
SEED = 42
EPOCHS = 2
PACK_CAP = 16
R63_DEPTHS = (100, 200, 500, 1000)
R63_PRETRAINED = {
    "config_id": "CE-R4",
    "checkpoint": "cross-encoder/ettin-reranker-68m-v1",
    "revision": "d166fa88ddde3c42bc3ee92f7df476d941c8204a",
    "representation": "F5/R1",
    "fields": ["product_name", "product_description", "product_features"],
    "query_representation": "Q0",
    "max_length": 256,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_export(folder, file_name, query_id, source, metadata):
    path = folder / file_name
    if fingerprint(path) != metadata["sha256"][file_name]:
        raise ValueError(f"Checksum mismatch: {path}")
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if int(row["query_id"]) != query_id or row["retriever_config_id"] != source:
                raise ValueError(f"Unexpected query or retriever in {path}")
            yield row


def load_training_inputs(exports, splits_dir):
    split = load_query_splits(splits_dir)
    train = split.loc[split["split"].eq("train")].sort_values("query_id")
    if not split.query_id.is_unique or split.groupby("query_group_id").split.nunique().gt(1).any():
        raise ValueError("Invalid frozen query splits.")
    qids = train.query_id.tolist()
    manifests = {source: read_json(exports / source / "config.json") for source in SOURCES}
    reference = manifests[SOURCES[0]]
    fingerprints = reference["fingerprints"]
    for file_name in ("query_splits.csv", "split_config.json"):
        if fingerprint(splits_dir / file_name) != fingerprints[file_name]:
            raise ValueError(f"Frozen split hash differs: {file_name}")
    for source, manifest in manifests.items():
        if (
            manifest["split"] != "train" or manifest["train_query_ids"] != qids
            or manifest["fingerprints"] != fingerprints or manifest["pool_size"] != 1000
            or manifest["retriever_config"]["config_id"] != source
        ):
            raise ValueError(f"Incompatible train export: {source}")
    config = reference["retriever_config"]
    if (
        config["representation"]["id"] != "F5" or config["representation"]["serialization"] != "R1"
        or config["encoder"]["checkpoint"] != "intfloat/e5-small-v2"
        or config["encoder"]["revision"] != "ffb93f3bd4047442299a41ebb6fa998a38507c52"
        or config["encoder"]["max_length"] != 512 or config["encoder"]["truncation_side"] != "right"
        or config["query_representation"] != {"method": "original"}
    ):
        raise ValueError("Unexpected E5 starting configuration.")

    grades, ranked, artifact_hashes = {}, {}, {}
    for q in qids:
        folders = {s: exports / s / "queries" / str(q) for s in SOURCES}
        metas = {s: read_json(folder / "metadata.json") for s, folder in folders.items()}
        for s, meta in metas.items():
            if meta["query_id"] != q or meta["retriever_config_id"] != s:
                raise ValueError(f"Unexpected query metadata: {folders[s]}")
        judged = {}
        for row in read_export(folders[SOURCES[0]], "judged_scores.csv", q, SOURCES[0], metas[SOURCES[0]]):
            pid, label = int(row["product_id"]), row["relevance_label"]
            if pid in judged or label not in LABELS:
                raise ValueError(f"Invalid train judgment for query {q}, product {pid}")
            judged[pid] = label
        grades[q], ranked[q] = judged, {}
        for s in SOURCES:
            seen = set()
            rows = read_export(folders[s], "candidates.csv", q, s, metas[s])
            for rank, row in enumerate(rows, 1):
                pid = int(row["product_id"])
                if (int(row["rank"]) != rank or rank > 1000 or pid in seen
                    or row["relevance_label"] != judged.get(pid, "Unjudged")):
                    raise ValueError(f"Invalid train candidate for query {q}, source {s}")
                seen.add(pid)
                if pid in judged:
                    ranked[q].setdefault(pid, {})[s] = rank
        artifact_hashes[q] = {s: meta["sha256"] for s, meta in metas.items()}

    if sum(map(len, grades.values())) != read_json(exports / SOURCES[0] / "summary.json")["judged_score_count"]:
        raise ValueError("Train judgment count differs from the E5 export summary.")
    return train.set_index("query_id").query_group_id.to_dict(), grades, ranked, reference, artifact_hashes


def hard_tier(ranks, depths=()):
    if depths:
        best = min(ranks.values(), default=1001)
        return next((tier for tier, depth in enumerate(depths) if best <= depth), len(depths))
    if any(ranks.get(s, 1001) <= 200 for s in SOURCES[:2]):
        return 0
    best = min(ranks.values(), default=1001)
    if best <= 200:
        return 1
    if best <= 500:
        return 2
    if best <= 1000:
        return 3
    return 4


TIERS = ("primary_top200", "additional_top200", "expanded_top500", "expanded_top1000", "random_fallback")


def tier_names(depths):
    return (*[f"union_top{depth}" for depth in depths], "random_fallback") if depths else TIERS


def generate(groups, grades, ranked, *, cap=PACK_CAP, depths=()):
    rng = Random(SEED)
    by_condition = {"B2": []} if depths else {"B1": [], "B2": []}
    names = tier_names(depths)
    for q, group in groups.items():
        labels = {label: sorted(pid for pid, grade in grades[q].items() if grade == label)
                  for label in LABELS}
        labels = {label: ids for label, ids in labels.items() if ids}
        if len(labels) < 2:
            continue
        anchor_label, *lower = labels
        count = min(cap, prod(map(len, labels.values())))
        tiers = {pid: hard_tier(ranked[q].get(pid, {}), depths) for grade in lower for pid in labels[grade]}
        used_packs = {condition: set() for condition in by_condition}
        anchor_order = rng.sample(labels[anchor_label], len(labels[anchor_label]))
        for epoch in range(1, EPOCHS + 1):
            anchors = [anchor_order[((epoch - 1) * count + slot) % len(anchor_order)]
                       for slot in range(count)]
            for condition, rows in by_condition.items():
                used_products, epoch_packs = set(), set()
                hard_slots = {
                    grade: set(rng.sample(range(count), (count + (epoch == 1)) // 2))
                    if condition == "B2" else set()
                    for grade in lower
                }
                # Reserve scarce hard examples before random slots consume them.
                order = sorted(range(count), key=lambda slot: -sum(slot in slots for slots in hard_slots.values()))
                epoch_rows = {}
                for slot in order:
                    anchor = anchors[slot]
                    seen = used_packs[condition]
                    blocked = sum(pack[0] == anchor for pack in seen)
                    options = []
                    for grade in lower:
                        candidates = rng.sample(labels[grade], len(labels[grade]))
                        hard = slot in hard_slots[grade]
                        candidates.sort(key=lambda pid: (pid in used_products, tiers[pid] if hard else 0))
                        # At most blocked products can be ruled out with the other grades fixed.
                        options.append(candidates[:blocked + 1])
                    selected = next((p for p in product(*options) if (anchor, *p) not in seen), None)
                    if selected is None:
                        selected = next(p for p in product(*options) if (anchor, *p) not in epoch_packs)
                    pack = (anchor, *selected)
                    seen.add(pack)
                    epoch_packs.add(pack)
                    used_products.update(selected)
                    members = [{"label": anchor_label, "product_id": anchor, "sampling": "matched_anchor",
                                "source_ranks": ranked[q].get(anchor, {})}]
                    for grade, pid in zip(lower, selected, strict=True):
                        hard = slot in hard_slots[grade]
                        sampling = names[tiers[pid]] if hard else "random"
                        members.append({"label": grade, "product_id": pid, "sampling": sampling,
                                        "source_ranks": ranked[q].get(pid, {})})
                    epoch_rows[slot] = {"epoch": epoch, "query_id": q, "query_group_id": group,
                                        "slot": slot + 1, "members": members}
                rows.extend(epoch_rows[slot] for slot in sorted(epoch_rows))
    return by_condition


def verify(packs, groups, grades, ranked, *, cap=PACK_CAP, depths=()):
    names = tier_names(depths)
    summaries = {}
    schedules = {}
    for condition, rows in packs.items():
        budgets, combinations, repeated = Counter(), Counter(), Counter()
        hard_requests = Counter()
        seen_packs, seen_epoch_packs = set(), set()
        per_grade, unique_pairs = {label: Counter() for label in LABELS}, set()
        matched = []
        for row in rows:
            q, epoch = row["query_id"], row["epoch"]
            if groups.get(q) != row["query_group_id"] or not 1 <= epoch <= EPOCHS:
                raise ValueError("Pack is outside the frozen train split.")
            budgets[q, epoch] += 1
            members = row["members"]
            expected = [label for label in LABELS if label in grades[q].values()]
            if len(expected) < 2 or [member["label"] for member in members] != expected:
                raise ValueError("Invalid graded pack.")
            combinations.update(f"{hi}>{lo}" for i, hi in enumerate(expected) for lo in expected[i + 1:])
            key = (q, *(m["product_id"] for m in members))
            repeated["all_epochs"] += key in seen_packs
            repeated["within_epoch"] += (epoch, key) in seen_epoch_packs
            seen_packs.add(key)
            seen_epoch_packs.add((epoch, key))
            matched.append((q, epoch, row["slot"], key[1]))
            for i, m in enumerate(members):
                pid, label, mode = m["product_id"], m["label"], m["sampling"]
                ranks = ranked[q].get(pid, {})
                if (
                    grades[q].get(pid) != label or m["source_ranks"] != ranks
                    or (i == 0 and mode != "matched_anchor")
                    or (i > 0 and mode != "random" and (condition == "B1" or mode != names[hard_tier(ranks, depths)]))
                ):
                    raise ValueError("Invalid product, label or source provenance.")
                per_grade[label][mode] += 1
                per_grade[label]["appearances"] += 1
                if i > 0 and mode != "random":
                    hard_requests[q, epoch, label] += 1
                if i > 0 and hard_tier(ranks, depths) < len(names) - 1:
                    per_grade[label]["lower_in_any_top1000"] += 1
                if (q, pid) in unique_pairs:
                    per_grade[label]["repeat_appearances"] += 1
                unique_pairs.add((q, pid))
        expected_budgets = {}
        for q, judged in grades.items():
            counts = Counter(judged.values())
            if len(counts) >= 2:
                for epoch in range(1, EPOCHS + 1):
                    expected_budgets[q, epoch] = min(cap, prod(counts.values()))
        if budgets != expected_budgets or repeated["within_epoch"]:
            raise ValueError("Pack budgets or within-epoch uniqueness differ from the protocol.")
        expected_requests = Counter()
        if condition == "B2":
            for (q, epoch), count in budgets.items():
                available = [label for label in LABELS if label in grades[q].values()]
                for label in available[1:]:
                    expected_requests[q, epoch, label] = (count + (epoch == 1)) // 2
        if hard_requests != expected_requests:
            raise ValueError("Hard request counts differ from the protocol.")
        for stats in per_grade.values():
            lower_count = stats["appearances"] - stats["matched_anchor"]
            fulfilled = sum(stats[key] for key in names[:-1])
            stats["lower_draws"] = lower_count
            stats["hard_requests"] = fulfilled + stats["random_fallback"]
            stats["fulfilled_hard_draws"] = fulfilled
            if depths:
                stats["realized_hard_share"] = fulfilled / lower_count if lower_count else None
                stats["random_fallback"] += 0
        schedules[condition] = matched
        summaries[condition] = {
            "packs": len(rows), "packs_by_epoch": dict(Counter(r["epoch"] for r in rows)),
            "eligible_queries": len({r["query_id"] for r in rows}),
            "eligible_query_groups": len({r["query_group_id"] for r in rows}),
            "comparisons": dict(combinations), "repeated_packs": dict(repeated),
            "unique_query_product_pairs": len(unique_pairs), "products_by_label": per_grade,
        }
    if "B1" in schedules and schedules["B1"] != schedules["B2"]:
        raise ValueError("B1 and B2 anchor draws or budgets differ.")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, default=ROOT / "results/train_retrieval")
    parser.add_argument("--splits-dir", type=Path, default=ROOT / "data/splits")
    parser.add_argument("--stage", choices=("r4", "r63"), default="r4")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    r63 = args.stage == "r63"
    if args.output is None:
        args.output = (ROOT / "results/reranking/r63-packs" if r63
                       else ROOT / "results/train_retrieval/r4_packs")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    groups, grades, ranked, baseline, artifact_hashes = load_training_inputs(args.exports, args.splits_dir)
    cap = 32 if r63 else PACK_CAP
    depths = R63_DEPTHS if r63 else ()
    packs = generate(groups, grades, ranked, cap=cap, depths=depths)
    summaries = verify(packs, groups, grades, ranked, cap=cap, depths=depths)
    if packs != generate(groups, grades, ranked, cap=cap, depths=depths):
        raise ValueError("Same-seed regeneration differs.")
    manifest = {
        "format_version": 1, "split": "train", "seed": SEED, "epochs": EPOCHS,
        "max_packs_per_query_per_epoch": cap, "hard_target_per_available_lower_grade": 0.5,
        "query_ids": list(groups), "baseline": baseline["retriever_config"],
        "python_version": platform.python_version(),
        "fingerprints": baseline["fingerprints"], "sources": list(SOURCES),
        "source_artifact_hashes": artifact_hashes, "generator_sha256": fingerprint(Path(__file__)),
        "training": {
            "shared_weights": True, "full_fine_tuning": True, "optimizer": "AdamW",
            "learning_rate": 2e-5, "weight_decay": 0.01, "scheduler": "linear_decay",
            "warmup_fraction": 0.1, "effective_batch_size": 16, "gradient_clip_norm": 1.0,
            "seed": SEED, "temperature": 0.05, "comparison_weights": [1, 1, 1],
            "loss": "mean(softplus((s_lower - s_higher) / temperature)) over available pairs per pack",
            "device_batch_size": None, "precision": None,
        },
        "summary": summaries,
    }
    if r63:
        diagnostics = summaries["B2"]
        diagnostics["train_queries"] = len(groups)
        diagnostics["single_grade_queries"] = sum(len(set(judged.values())) == 1 for judged in grades.values())
        diagnostics["no_judgment_queries"] = sum(not judged for judged in grades.values())
        manifest.pop("training")
        manifest["pretrained"] = R63_PRETRAINED
        manifest["hard_candidate_union_depths"] = list(depths)
        manifest["summary"] = diagnostics
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=f".{args.stage}-packs-") as temp:
        staging = Path(temp) / "export"
        staging.mkdir()
        manifest["file_sha256"] = {}
        for condition, rows in packs.items():
            path = staging / ("packs.jsonl" if r63 else f"{condition}.jsonl")
            with path.open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
            manifest["file_sha256"][path.name] = fingerprint(path)
        if r63:
            summary_path = staging / "summary.json"
            summary_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            manifest["file_sha256"][summary_path.name] = fingerprint(summary_path)
        with (staging / "manifest.json").open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2, sort_keys=True)
            file.write("\n")
        staging.rename(args.output)
    print(json.dumps(manifest["summary"], indent=2))


if __name__ == "__main__":
    main()
