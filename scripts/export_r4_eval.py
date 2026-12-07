"""Package verified R4 checkpoints and indexes for local validation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from tqdm.auto import tqdm

from intelligent_product_search.data import fingerprint
from intelligent_product_search.retrieval.dense_config import (
    catalog_cache_identity,
    checkpoint_fingerprint,
    load_config,
)

RUNS = {
    "r4_b2_fp16": ("B2", 2e-5),
    "r4_b3": ("B2", 5e-6),
    "r4_b1_random": ("B1", 2e-5),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluation_files(root, run_ids, epochs):
    files, specs, checkpoint_orders, encodings = set(), [], [], []
    if "r4_b1_random" in run_ids and (list(run_ids) != ["r4_b1_random"] or list(epochs) != [2]):
        raise ValueError("Export B1 Random separately with its final index only.")
    for run_id in run_ids:
        run = root / "results/r4" / run_id
        spec = read_json(run / "run.json")
        condition, learning_rate = RUNS[run_id]
        if (spec["run_id"] != run_id or spec["condition"] != condition
            or spec["precision"] != "fp16" or spec["training"]["learning_rate"] != learning_rate):
            raise ValueError(f"Unexpected follow-up training settings: {run_id}")
        specs.append({k: v for k, v in spec.items() if k not in ("run_id", "training")}
                     | {"training": {k: v for k, v in spec["training"].items() if k != "learning_rate"}})
        files.update((run / "run.json", run / "training_summary.json"))
        summaries, orders = {}, []
        for epoch in (1, 2):
            folder = run / f"epoch_{epoch}"
            model, log = folder / "model", folder / "loss.jsonl"
            summary_path = folder / "epoch_summary.json"
            summary = summaries[epoch] = read_json(summary_path)
            required = ("model.safetensors", "modules.json", "config.json",
                        "tokenizer.json", "1_Pooling/config.json")
            if (any(not (model / name).is_file() for name in required)
                or checkpoint_fingerprint(model) != summary["checkpoint_sha256"]
                or fingerprint(log) != summary["loss_sha256"]):
                raise ValueError(f"Incomplete or corrupt checkpoint: {folder}")
            orders.append(summary["pack_order_sha256"])
            files.update((summary_path, log))
            files.update(p for p in model.rglob("*") if p.is_file())
        checkpoint_orders.append(orders)
        for epoch in epochs:
            config_id = f"{run_id}_e{epoch}"
            config_path = root / "configs/dense" / f"{config_id}.json"
            cfg = load_config(config_path)
            if (
                cfg["config_id"] != config_id or cfg["evaluation"]["split"] != "validation"
                or cfg["encoder"]["checkpoint"] != f"results/r4/{run_id}/epoch_{epoch}/model"
                or cfg["encoder"]["checkpoint_sha256"] != summaries[epoch]["checkpoint_sha256"]
                or cfg["encoding"]["precision"] != "fp16"
            ):
                raise ValueError(f"Configuration does not match the FP16 checkpoint: {config_path}")
            encodings.append(cfg["encoding"])
            index = root / "results/dense/catalog_indexes" / config_id
            metadata_path = index / "metadata.json"
            meta = read_json(metadata_path)
            if meta["identity"] != catalog_cache_identity(cfg, spec["catalog_sha256"]):
                raise ValueError(f"Index identity mismatch: {index}")
            files.update((config_path, metadata_path))
            for name in ("embeddings.npy", "product_ids.npy"):
                path = index / name
                if fingerprint(path) != meta["sha256"][name]:
                    raise ValueError(f"Index checksum mismatch: {path}")
                files.add(path)
    for values in (specs, checkpoint_orders, encodings):
        if any(value != values[0] for value in values[1:]):
            raise ValueError("The follow-ups differ in settings, GPU environment or pack order.")
    if not files or any(
        not path.is_file() or path.stat().st_size == 0
        or path.name == "state.pt" or "r4_smoke" in path.relative_to(root).parts
        for path in files
    ):
        raise ValueError("Missing or forbidden archive input.")
    return sorted(files)


def export(root, archive, run_ids, epochs):
    files = evaluation_files(root, run_ids, epochs)
    expected = {path.relative_to(root).as_posix(): path.stat().st_size for path in files}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".r4-export-", dir=archive.parent) as temp:
        staging = Path(temp) / archive.name
        with ZipFile(staging, "w", compression=ZIP_STORED) as target, tqdm(
            total=sum(expected.values()), desc="Archive", unit="B", unit_scale=True,
        ) as progress:
            for path in files:
                name = path.relative_to(root).as_posix()
                target.write(path, name)
                progress.update(expected[name])
        with ZipFile(staging) as target:
            entries = target.infolist()
            actual = {entry.filename: entry.file_size for entry in entries}
            if len(entries) != len(expected) or actual != expected or target.testzip() is not None:
                raise ValueError("Archive content or CRC verification failed.")
        if staging.stat().st_size <= 22:
            raise ValueError("Evaluation archive is empty.")
        staging.replace(archive)
    print(f"Verified {len(expected)} entries in {archive} ({archive.stat().st_size:,} bytes).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", choices=tuple(RUNS),
                        default=["r4_b2_fp16", "r4_b3"])
    parser.add_argument("--epochs", nargs="+", type=int, choices=(1, 2), default=[2])
    args = parser.parse_args()
    export(args.output_root, args.archive, args.runs, sorted(set(args.epochs)))


if __name__ == "__main__":
    main()
