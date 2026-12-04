"""Encode D1/D2 catalog indexes sequentially using DenseEncoder."""

import argparse
import json
import os
import platform
import re
import sys
from collections.abc import Callable, Sequence
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np
import pandas as pd

from intelligent_product_search.data import fingerprint, load_dataset
from intelligent_product_search.preprocessing.representation import (
    REPRESENTATION_FIELDS,
    build_product_text,
)
from intelligent_product_search.retrieval.dense_index import (
    load_index,
    normalize_embeddings,
    save_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BATCH_SIZE = 16


class CatalogEncoder(Protocol):
    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Apply configured document formatting and return one float vector per text in order."""
        ...


# The factory receives the encoder settings from JSON and must load the pinned model on CPU.
EncoderFactory = Callable[..., CatalogEncoder]


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["method"] != "dense" or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", config["config_id"]):
        raise ValueError("Invalid dense method or configuration ID.")

    rep_id = {"D1": "F1", "D2": "F2"}.get(config["experiment_id"])
    if rep_id is None or config["representation"] != {
        "id": rep_id,
        "fields": list(REPRESENTATION_FIELDS[rep_id]),
        "serialization": "R1",
    }:
        raise ValueError("Expected the D1/F1 or D2/F2 R1 representation.")
    if config["query_representation"] != {"method": "original"}:
        raise ValueError("Expected Q0 query representation.")
    if config["encoding"] != {
        "device": "cpu",
        "batch_size": BATCH_SIZE,
        "normalization": "l2",
        "dtype": "float32",
    }:
        raise ValueError("Expected CPU encoding with batch size 16 and L2-normalized float32.")

    encoder = config["encoder"]
    if (
        set(encoder)
        != {
            "checkpoint",
            "revision",
            "tokenizer",
            "pooling",
            "max_length",
            "truncation_side",
            "query_prefix",
            "document_prefix",
            "dimensions",
        }
        or not isinstance(encoder["checkpoint"], str)
        or not encoder["checkpoint"]
        or not re.fullmatch(r"[a-f0-9]{40}", encoder["revision"])
        or encoder["tokenizer"] != "checkpoint"
        or encoder["pooling"] not in ("checkpoint", "cls", "mean")
        or encoder["truncation_side"] != "right"
        or not all(isinstance(encoder[key], str) for key in ("query_prefix", "document_prefix"))
        or not all(
            type(encoder[key]) is int and encoder[key] > 0 for key in ("max_length", "dimensions")
        )
    ):
        raise ValueError("Invalid checkpoint settings.")
    return config


def encode_catalog(
    config: dict,
    products: pd.DataFrame,
    catalog_sha256: str,
    output_dir: Path,
    encoder_factory: EncoderFactory,
) -> None:
    config_id = config["config_id"]
    path = output_dir / config_id
    product_ids = products["product_id"].to_numpy(dtype=np.int64)
    identity = {
        "catalog_sha256": catalog_sha256,
        "representation": config["representation"],
        "encoder": config["encoder"],
        "encoding": config["encoding"],
    }
    started = perf_counter()
    if path.exists():
        load_index(path, identity, product_ids)
        print(f"{config_id}: reused validated cache in {perf_counter() - started:.2f}s", flush=True)
        return

    print(f"{config_id}: preparing {len(products):,} products", flush=True)
    fields = config["representation"]["fields"]
    texts = [
        build_product_text(product, fields=fields)
        for product in products[fields].to_dict("records")
    ]
    serialization_seconds = perf_counter() - started
    started = perf_counter()
    encoder = encoder_factory(config["encoder"].copy(), device="cpu")
    model_load_seconds = perf_counter() - started
    dimensions = config["encoder"]["dimensions"]
    embeddings = np.empty((len(texts), dimensions), dtype=np.float32)
    started = perf_counter()
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        vectors = encoder.encode_documents(batch)
        if not isinstance(vectors, np.ndarray) or vectors.shape != (len(batch), dimensions):
            raise ValueError(f"{config_id}: unexpected embedding shape at catalog row {start}.")
        embeddings[start : start + len(batch)] = normalize_embeddings(vectors)
    encoding_seconds = perf_counter() - started

    software = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "torch", "transformers", "sentence-transformers"):
        try:
            software[package] = version(package)
        except PackageNotFoundError:
            software[package] = None

    stats = {
        "config_id": config_id,
        "serialization_seconds": serialization_seconds,
        "model_load_seconds": model_load_seconds,
        "encoding_seconds": encoding_seconds,
        "products_per_second": len(texts) / encoding_seconds,
        "product_count": len(texts),
        "embedding_bytes": embeddings.nbytes,
        "software": software,
        "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "TOKENIZERS_PARALLELISM",
            )
        },
    }
    started = perf_counter()
    save_index(path, embeddings, product_ids, identity, stats)
    print(
        f"{config_id}: encoded in {encoding_seconds:.2f}s, saved in "
        f"{perf_counter() - started:.2f}s to {path}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        help="Repeat to choose execution order. Defaults to all D1/D2 configs.",
    )
    parser.add_argument(
        "--encoder",
        default="intelligent_product_search.retrieval.encoder:make_encoder",
        metavar="MODULE:FACTORY",
        help="Override the default DenseEncoder factory (settings, device='cpu').",
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/raw/wands")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data/splits")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "results/dense/catalog_indexes"
    )
    args = parser.parse_args()
    module, separator, factory_name = args.encoder.partition(":")
    if not separator or not module or not factory_name:
        parser.error("--encoder requires MODULE:FACTORY")

    def encoder_factory(settings: dict, *, device: str) -> CatalogEncoder:
        factory = getattr(import_module(module), factory_name)
        return factory(settings, device=device)

    paths = args.config or sorted((PROJECT_ROOT / "configs/dense").glob("d[12]_*.json"))
    if not paths:
        parser.error("No dense configurations found.")

    products, _, _ = load_dataset(args.data_dir, args.splits_dir)
    catalog_sha256 = fingerprint(args.data_dir / "product.csv")
    failed = False
    for path in paths:
        try:
            config = load_config(path)
            encode_catalog(config, products, catalog_sha256, args.output_dir, encoder_factory)
        # A caller-supplied encoder can fail with backend-specific exceptions.
        except Exception as error:  # noqa: BLE001
            failed = True
            print(f"{path}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
