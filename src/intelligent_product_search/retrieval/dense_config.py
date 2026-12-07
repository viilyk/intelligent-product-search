import hashlib
import json
import re
from pathlib import Path

from intelligent_product_search.preprocessing.representation import REPRESENTATION_FIELDS

BATCH_SIZE = 16


def checkpoint_fingerprint(path: Path) -> str:
    """Hash a local model directory independently of its location."""
    files = sorted(file for file in path.rglob("*") if file.is_file())
    if not files:
        raise ValueError(f"No checkpoint files in {path}")
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(path).as_posix().encode() + b"\0")
        with file.open("rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    return digest.hexdigest()


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["method"] != "dense" or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", config["config_id"]):
        raise ValueError("Invalid dense method or configuration ID.")

    allowed = {
        "D1": {"F1"}, "D2": {"F2"}, "D3": {"F5"}, "D4": {"F1", "F4", "F6", "F7"}, "R4": {"F5"},
    }
    rep_id = config["representation"]["id"]
    if rep_id not in allowed.get(config["experiment_id"], ()) or config["representation"] != {
        "id": rep_id,
        "fields": list(REPRESENTATION_FIELDS[rep_id]),
        "serialization": "R1",
    }:
        raise ValueError("Expected the ordered R1 fields for the dense experiment.")
    if config["query_representation"] != {"method": "original"}:
        raise ValueError("Expected Q0 query representation.")
    encoding = config["encoding"]
    adapted = config["experiment_id"] == "R4"
    if adapted:
        if (
            set(encoding) != {"device", "batch_size", "normalization", "dtype", "precision"}
            or encoding["device"] != "cuda"
            or type(encoding["batch_size"]) is not int or encoding["batch_size"] <= 0
            or encoding["normalization"] != "l2" or encoding["dtype"] != "float32"
            or encoding["precision"] not in ("fp32", "fp16", "bf16")
        ):
            raise ValueError("Invalid R4 GPU catalog encoding settings.")
    elif encoding != {
        "device": "cpu",
        "batch_size": BATCH_SIZE,
        "normalization": "l2",
        "dtype": "float32",
    }:
        raise ValueError("Expected CPU encoding with batch size 16 and L2-normalized float32.")

    encoder = config["encoder"]
    expected_encoder_keys = {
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
    if adapted:
        expected_encoder_keys.add("checkpoint_sha256")
    if (
        set(encoder) != expected_encoder_keys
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
    if adapted and not re.fullmatch(r"[a-f0-9]{64}", encoder["checkpoint_sha256"]):
        raise ValueError("Invalid R4 checkpoint checksum.")
    return config


def catalog_cache_identity(config: dict, catalog_sha256: str) -> dict:
    return {
        "catalog_sha256": catalog_sha256,
        "representation": config["representation"],
        "encoder": config["encoder"],
        "encoding": config["encoding"],
    }
