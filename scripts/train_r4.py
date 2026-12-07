"""Train or smoke-test the R4 bi-encoder and encode its catalog on CUDA."""

import argparse
import hashlib
import json
import math
import platform
import random
import re
from collections import defaultdict
from contextlib import nullcontext
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
import torch
from encode_catalog import encode_catalog
from torch.nn import functional as F
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from intelligent_product_search.data import fingerprint
from intelligent_product_search.preprocessing.representation import build_product_text
from intelligent_product_search.retrieval.dense_config import checkpoint_fingerprint, load_config
from intelligent_product_search.retrieval.dense_persistence import (
    normalize_embeddings,
    validate_index_arrays,
)
from intelligent_product_search.retrieval.encoder import DenseEncoder

GRADES = ("Exact", "Partial", "Irrelevant")
PRECISIONS = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def graded_pairwise_loss(scores, present, temperature):
    """Mean over available ordered comparisons per pack, then over packs."""
    higher, lower = (0, 0, 1), (1, 2, 2)
    mask = present[:, higher] & present[:, lower]
    scores = scores.float()
    losses = F.softplus((scores[:, lower] - scores[:, higher]) / temperature)
    return (losses.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)).mean()


def autocast(precision):
    return (nullcontext() if precision == "fp32"
            else torch.autocast(device_type="cuda", dtype=PRECISIONS[precision]))


def resolve_precision(requested):
    if requested in ("fp32", "fp16"):
        return requested
    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        # Older PyTorch exposes no emulation switch. NVIDIA Ampere or newer is required.
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8

    if requested == "auto":
        return "bf16" if native_bf16 else "fp16"

    if requested == "bf16" and not native_bf16:
        raise ValueError(
            "This GPU does not natively support bf16. "
            "Use auto or fp16."
        )

    return requested


def effective_training(manifest, learning_rate):
    settings = manifest["training"].copy()
    if learning_rate is not None:
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        settings["learning_rate"] = learning_rate
    return settings


def run_id(args):
    return args.run_id or f"r4_{args.condition.lower()}"


def catalog_id(args):
    return run_id(args) if args.epoch is None else f"{run_id(args)}_e{args.epoch}"


def environment():
    return {
        "gpu": torch.cuda.get_device_name(), "compute_capability": list(torch.cuda.get_device_capability()),
        "cuda": torch.version.cuda, "python": platform.python_version(),
        **{name: version(name) for name in (
            "torch", "transformers", "tokenizers", "sentence-transformers", "numpy", "pandas",
        )},
    }


def checkpoint_settings(epoch, settings, checksum=None):
    path = epoch / "model"
    actual = checkpoint_fingerprint(path)
    if checksum is not None and actual != checksum:
        raise ValueError(f"Checkpoint checksum differs: {path}")
    return settings | {"checkpoint": str(path), "checkpoint_sha256": actual}


def pack_forward(encoder, batch, query_text, product_text, precision, temperature):
    model = encoder.model
    queries = []
    docs, pack_ids, grade_ids = [], [], []
    for i, pack in enumerate(batch):
        queries.append(encoder.query_prefix + query_text[pack["query_id"]])
        for member in pack["members"]:
            docs.append(encoder.document_prefix + product_text[member["product_id"]])
            pack_ids.append(i)
            grade_ids.append(GRADES.index(member["label"]))

    def embed(texts):
        features = {key: value.to("cuda") for key, value in model.tokenize(texts).items()}
        with autocast(precision):
            vectors = model(features)["sentence_embedding"]
        return F.normalize(vectors.float(), dim=1)

    q_vectors, d_vectors = embed(queries), embed(docs)
    row = torch.tensor(pack_ids, device="cuda")
    col = torch.tensor(grade_ids, device="cuda")
    similarity = (q_vectors[row] * d_vectors).sum(dim=1)
    scores = similarity.new_zeros((len(batch), len(GRADES))).index_put((row, col), similarity)
    present = torch.zeros_like(scores, dtype=torch.bool)
    present[row, col] = True
    return graded_pairwise_loss(scores, present, temperature)


def load_inputs(args):
    manifest_path = args.packs / "manifest.json"
    manifest = read_json(manifest_path)
    config = load_config(args.baseline)
    fingerprints = manifest["fingerprints"]
    products_path = args.data / "product.csv"
    queries_path = args.data / "query.csv"
    if (
        manifest["split"] != "train" or manifest["baseline"] != config
        or fingerprint(products_path) != fingerprints["product.csv"]
        or fingerprint(queries_path) != fingerprints["query.csv"]
    ):
        raise ValueError("Training manifest, pinned baseline or WANDS inputs disagree.")

    path = args.packs / f"{args.condition}.jsonl"
    if fingerprint(path) != manifest["file_sha256"][path.name]:
        raise ValueError(f"Pack checksum mismatch: {path}")
    epochs = defaultdict(list)
    train_ids = set(manifest["query_ids"])
    with path.open(encoding="utf-8") as file:
        for line in file:
            pack = json.loads(line)
            grades = [m["label"] for m in pack["members"]]
            if (
                pack["query_id"] not in train_ids or not 1 <= pack["epoch"] <= manifest["epochs"]
                or len(set(grades)) != len(grades) or not 2 <= len(grades) <= 3
                or any(grade not in GRADES for grade in grades)
                or len({m["product_id"] for m in pack["members"]}) != len(grades)
            ):
                raise ValueError("Unexpected query, epoch, products or grades in training pack.")
            epochs[pack["epoch"]].append(pack)
    if {str(epoch): len(rows) for epoch, rows in epochs.items()} != (
        manifest["summary"][args.condition]["packs_by_epoch"]
    ):
        raise ValueError("Pack counts differ from the manifest.")

    fields = config["representation"]["fields"]
    products = pd.read_csv(products_path, sep="\t", usecols=["product_id", *fields])
    queries = pd.read_csv(queries_path, sep="\t", usecols=["query_id", "query"])
    query_text = queries.loc[queries.query_id.isin(train_ids)].set_index("query_id")["query"].to_dict()
    needed = {m["product_id"] for rows in epochs.values() for p in rows for m in p["members"]}
    product_text = {
        row["product_id"]: build_product_text(row, fields=fields)
        for row in products.loc[products.product_id.isin(needed)].to_dict("records")
    }
    if set(query_text) != train_ids or set(product_text) != needed:
        raise ValueError("A packed product or train query is missing from WANDS.")
    return manifest, config, epochs, query_text, product_text


def run_epoch(encoder, rows, query_text, product_text, hparams, args, precision,
              optimizer, scheduler, scaler, epoch, log_path):
    model = encoder.model
    model.train()
    effective = hparams["effective_batch_size"]
    with log_path.open("w", encoding="utf-8") as log, tqdm(
        range(0, len(rows), effective), desc=f"{run_id(args)} epoch {epoch}", unit="update", leave=True,
    ) as progress:
        for start in progress:
            window = rows[start:start + effective]
            lr = optimizer.param_groups[0]["lr"]
            original_scale = scaler.get_scale()
            for attempt in range(3):
                optimizer.zero_grad(set_to_none=True)
                window_loss = 0.0
                for offset in range(0, len(window), args.microbatch):
                    batch = window[offset:offset + args.microbatch]
                    loss = pack_forward(encoder, batch, query_text, product_text,
                                        precision, hparams["temperature"])
                    weight = len(batch) / len(window)
                    scaler.scale(loss * weight).backward()
                    window_loss += float(loss.detach()) * weight

                if not math.isfinite(window_loss):
                    raise FloatingPointError("Nonfinite loss. Try bf16 or fp32.")
                if args.smoke and scaler.is_enabled() and attempt == 0:
                    # Exercise overflow recovery even when the real smoke gradients are finite.
                    grad = next(p.grad for p in model.parameters() if p.grad is not None)
                    grad.fill_(float("inf"))
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), hparams["gradient_clip_norm"])
                if torch.isfinite(norm):
                    scaler.step(optimizer)
                    scaler.update()
                    break
                if not scaler.is_enabled() or attempt == 2:
                    raise FloatingPointError("Nonfinite gradients. Try bf16 or fp32.")
                # Discard this update and retry the same packs at a lower loss scale.
                scaler.update(scaler.get_scale() * 0.5)
            scheduler.step()
            update = start // effective + 1
            event = {"epoch": epoch, "update": update, "packs": len(window),
                     "loss": window_loss, "learning_rate": lr, "gradient_norm": float(norm),
                     "overflow_retries": attempt, "loss_scale": scaler.get_scale()}
            if args.smoke and scaler.is_enabled():
                if attempt < 1 or scaler.get_scale() >= original_scale or not optimizer.state:
                    raise RuntimeError("FP16 smoke did not verify overflow recovery and an optimizer step.")
                print("FP16 smoke verified scaled backward, overflow retry and optimizer update.", flush=True)
            log.write(json.dumps(event) + "\n")
            progress.set_postfix(loss=f"{window_loss:.4f}", refresh=False)


def train(args, precision, run):
    manifest, config, epochs, query_text, product_text = load_inputs(args)
    hparams = effective_training(manifest, args.learning_rate)
    seed = manifest["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    run.mkdir(parents=True, exist_ok=True)
    legacy = {"condition": args.condition, "microbatch": args.microbatch, "precision": precision,
              "packs_manifest_sha256": fingerprint(args.packs / "manifest.json"), "training": hparams}
    spec = legacy | {
        "run_id": run_id(args), "baseline": config, "epochs": manifest["epochs"],
        "pack_sha256": manifest["file_sha256"][f"{args.condition}.jsonl"],
        "catalog_sha256": manifest["fingerprints"]["product.csv"],
        "epoch_order": "saved order shuffled with random.Random(seed + epoch)",
        "environment": environment(),
    }
    spec_path = run / "run.json"
    if spec_path.exists():
        existing = read_json(spec_path)
        if existing != spec and not (args.run_id is None and args.learning_rate is None
                                     and existing == legacy):
            raise ValueError(f"Training options differ from the existing run in {run}")
    else:
        with spec_path.open("x", encoding="utf-8") as file:
            json.dump(spec, file, indent=2)
            file.write("\n")

    effective = hparams["effective_batch_size"]
    if not 1 <= args.microbatch <= effective:
        raise ValueError(f"Microbatch must be between 1 and {effective}.")
    if args.smoke:
        # Cover incomplete grade packs and use long products to exercise the 512-token path.
        rows = epochs[1]
        rows = sorted(rows, key=lambda p: -max(len(product_text[m["product_id"]]) for m in p["members"]))
        pairs = [p for p in rows if len(p["members"]) == 2][: min(4, effective // 2)]
        triples = [p for p in rows if len(p["members"]) == 3][:effective - len(pairs)]
        epochs = {1: pairs + triples}

    stop = len(epochs)
    completed = 0
    encoder_settings = config["encoder"]
    for epoch in range(1, stop + 1):
        target = run / f"epoch_{epoch}"
        if not target.exists():
            if any((run / f"epoch_{i}").exists() for i in range(epoch + 1, stop + 1)):
                raise ValueError("Checkpoints must be contiguous.")
            break
        if not (target / "state.pt").is_file():
            raise ValueError(f"Existing checkpoint has no trainer state: {target}")
        if (target / "epoch_summary.json").is_file():
            summary = read_json(target / "epoch_summary.json")
            checkpoint_settings(target, config["encoder"], summary["checkpoint_sha256"])
            if fingerprint(target / "loss.jsonl") != summary["loss_sha256"]:
                raise ValueError(f"Checkpoint loss log checksum differs: {target}")
            if fingerprint(target / "state.pt") != summary["state_sha256"]:
                raise ValueError(f"Checkpoint trainer state checksum differs: {target}")
        elif args.run_id:
            raise ValueError(f"Missing epoch provenance: {target}")
        completed = epoch
    if completed == stop:
        print(f"Reusing {completed} completed epoch checkpoints in {run}", flush=True)
        if args.smoke:
            smoke_catalog(args, config, run / "epoch_1", precision, product_text)
        else:
            save_training_summary(run, completed)
        return
    if completed:
        previous = run / f"epoch_{completed}"
        state = torch.load(previous / "state.pt", map_location="cpu", weights_only=True)
        encoder_settings = checkpoint_settings(previous, encoder_settings, state["checkpoint_sha256"])
    encoder = DenseEncoder(encoder_settings, device="cuda")
    optimizer = torch.optim.AdamW(encoder.model.parameters(), lr=hparams["learning_rate"],
                                  weight_decay=hparams["weight_decay"])
    steps = sum(math.ceil(len(rows) / effective) for rows in epochs.values())
    warmup = math.ceil(steps * hparams["warmup_fraction"]) if not args.smoke else 0
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)
    scaler = torch.cuda.amp.GradScaler(enabled=precision == "fp16", init_scale=1024)
    if completed:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    remaining = range(completed + 1, stop + 1)
    for epoch in tqdm(remaining, desc=f"{run_id(args)} training", unit="epoch"):
        rows = epochs[epoch].copy()
        random.Random(seed + epoch).shuffle(rows)
        target = run / f"epoch_{epoch}"
        with TemporaryDirectory(prefix=f".epoch_{epoch}-", dir=run) as temp:
            staging = Path(temp) / "checkpoint"
            staging.mkdir()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            run_epoch(encoder, rows, query_text, product_text, hparams, args, precision,
                      optimizer, scheduler, scaler, epoch, staging / "loss.jsonl")
            torch.cuda.synchronize()
            epoch_stats = {
                "epoch": epoch, "training_seconds": perf_counter() - started,
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            model_dir = staging / "model"
            encoder.model.save_pretrained(str(model_dir), safe_serialization=True)
            sha256 = checkpoint_fingerprint(model_dir)
            torch.save({
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "checkpoint_sha256": sha256,
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            }, staging / "state.pt")
            write_json(staging / "epoch_summary.json", epoch_stats | {
                "epoch_wall_seconds": perf_counter() - started,
                "checkpoint_sha256": sha256, "loss_sha256": fingerprint(staging / "loss.jsonl"),
                "state_sha256": fingerprint(staging / "state.pt"),
                "pack_order_sha256": hashlib.sha256(json.dumps([
                    [row["query_id"], row["slot"]] for row in rows
                ]).encode()).hexdigest(),
            })
            staging.rename(target)
    if args.smoke:
        del optimizer, scheduler, scaler, encoder
        torch.cuda.empty_cache()
        smoke_catalog(args, config, target, precision, product_text)
    else:
        save_training_summary(run, stop)


def save_training_summary(run, epochs):
    paths = [run / f"epoch_{i}" / "epoch_summary.json" for i in range(1, epochs + 1)]
    if all(path.is_file() for path in paths):
        stats = [read_json(path) for path in paths]
        write_json(run / "training_summary.json", {
            "epochs": stats, "training_seconds": sum(row["training_seconds"] for row in stats),
            "epoch_wall_seconds": sum(row["epoch_wall_seconds"] for row in stats),
            **{key: max(row[key] for row in stats) for key in (
                "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes",
            )},
        })


class CatalogEncoder(DenseEncoder):
    def __init__(self, settings, device, batch_size, precision):
        super().__init__(settings, device=device)
        self.batch_size = batch_size
        self.precision = precision

    def encode_documents(self, texts):
        with autocast(self.precision):
            vectors = self.model.encode(
                [self.document_prefix + text for text in texts],
                batch_size=self.batch_size, convert_to_numpy=True, normalize_embeddings=False,
                show_progress_bar=False, prompt="",
            )
        return vectors.astype("float32", copy=False)


def smoke_catalog(args, config, epoch, precision, product_text):
    import numpy as np

    if precision == "fp16":
        events = [json.loads(line) for line in (epoch / "loss.jsonl").read_text().splitlines()]
        if len(events) != 1 or events[0]["overflow_retries"] < 1:
            raise ValueError("FP16 smoke checkpoint lacks the overflow recovery check.")
    state = torch.load(epoch / "state.pt", map_location="cpu", weights_only=True)
    model = CatalogEncoder(
        config["encoder"] | {"checkpoint": str(epoch / "model"),
                             "checkpoint_sha256": state["checkpoint_sha256"]},
        "cuda", args.catalog_batch, precision,
    )
    ids = sorted(product_text, key=lambda pid: -len(product_text[pid]))[:args.catalog_batch]
    vectors = normalize_embeddings(model.encode_documents([product_text[pid] for pid in ids]))
    validate_index_arrays(vectors, np.asarray(ids, dtype=np.int64))
    print(f"GPU smoke passed, including checkpoint reload and {len(ids)} GPU document vectors.",
          flush=True)


def encode(args, precision, run):
    manifest = read_json(args.packs / "manifest.json")
    config = load_config(args.baseline)
    if config != manifest["baseline"]:
        raise ValueError("Catalog baseline differs from the training manifest.")
    spec = read_json(run / "run.json")
    if (spec["packs_manifest_sha256"] != fingerprint(args.packs / "manifest.json")
        or spec["condition"] != args.condition or spec.get("run_id", run_id(args)) != run_id(args)
        or spec["training"] != effective_training(manifest, args.learning_rate)):
        raise ValueError("Checkpoint uses a different training specification.")
    epoch_number = manifest["epochs"] if args.epoch is None else args.epoch
    if not 1 <= epoch_number <= manifest["epochs"]:
        raise ValueError("Epoch is outside the training budget.")
    epoch = run / f"epoch_{epoch_number}"
    summary = epoch / "epoch_summary.json"
    if summary.is_file():
        checksum = read_json(summary)["checkpoint_sha256"]
    else:
        state = torch.load(epoch / "state.pt", map_location="cpu", weights_only=True)
        checksum = state["checkpoint_sha256"]
    model = epoch / "model"
    if fingerprint(args.data / "product.csv") != manifest["fingerprints"]["product.csv"]:
        raise ValueError("Catalog fingerprint differs from the training manifest.")
    sha256 = checkpoint_fingerprint(model)
    if sha256 != checksum:
        raise ValueError("Checkpoint model files differ from trainer state.")
    config_id = catalog_id(args)
    config.update(config_id=config_id, experiment_id="R4")
    config["encoder"].update(checkpoint=str(model.relative_to(args.output_root)), checkpoint_sha256=sha256)
    config["encoding"].update(device="cuda", batch_size=args.catalog_batch, precision=precision)
    path = args.output_root / "configs" / "dense" / f"{config_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and read_json(path) != config:
        raise ValueError(f"Refusing to replace an incompatible catalog config: {path}")
    if not path.exists():
        with path.open("x", encoding="utf-8") as file:
            json.dump(config, file, indent=2)
            file.write("\n")
    config = load_config(path)
    products = pd.read_csv(args.data / "product.csv", sep="\t")
    encode_catalog(
        config, products, manifest["fingerprints"]["product.csv"],
        args.output_root / "results" / "dense" / "catalog_indexes",
        lambda settings, device: CatalogEncoder(
            settings | {"checkpoint": str(model)}, device, args.catalog_batch, precision,
        ),
        show_progress=True,
    )
    print(f"Evaluation config: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["B1", "B2"], default="B1")
    parser.add_argument("--run-id", help="Independent experiment ID. Defaults to the legacy condition ID.")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--epoch", type=int, help="Checkpoint to encode. Omit for the legacy final ID.")
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--catalog-batch", type=int, default=16)
    parser.add_argument("--precision", choices=["auto", *PRECISIONS], default="auto")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--encode", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", run_id(args)):
        parser.error("Run ID must contain lowercase letters, digits, hyphens or underscores.")
    if args.epoch is not None and not args.encode:
        parser.error("--epoch is for independent catalog encoding.")
    if args.catalog_batch < 1:
        parser.error("Catalog batch size must be positive.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required. Select a GPU accelerator for the Kaggle notebook.")
    precision = resolve_precision(args.precision)
    prefix = "r4_smoke" if args.smoke else "r4"
    run = args.output_root / "results" / prefix / run_id(args)
    print(f"{torch.cuda.get_device_name()} | {args.condition} | {precision}", flush=True)
    if args.encode:
        encode(args, precision, run)
    else:
        train(args, precision, run)


if __name__ == "__main__":
    main()
