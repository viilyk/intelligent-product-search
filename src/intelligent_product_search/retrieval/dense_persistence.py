"""Persistence for aligned catalog embeddings and their cache identity."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from intelligent_product_search.data import fingerprint


def normalize_embeddings(vectors: np.ndarray) -> np.ndarray:
    """Return finite unit vectors in float32, rejecting invalid input rows."""
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2 or vectors.dtype.kind != "f":
        raise ValueError("Expected a two-dimensional floating-point embedding matrix.")

    # Accumulate in float64 to avoid overflow/underflow for float32 model outputs.
    vectors = vectors.astype(np.float32)
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embeddings must have finite, nonzero row norms.")
    return (vectors / norms[:, None]).astype(np.float32)


def validate_index_arrays(
    embeddings: np.ndarray,
    product_ids: np.ndarray,
) -> None:
    """Validate the shared in-memory and persisted dense index format."""
    if (
        not isinstance(product_ids, np.ndarray)
        or product_ids.dtype != np.int64
        or product_ids.ndim != 1
        or not product_ids.size
        or np.unique(product_ids).size != product_ids.size
    ):
        raise ValueError("Expected a nonempty vector of unique int64 product IDs.")

    if (
        not isinstance(embeddings, np.ndarray)
        or embeddings.dtype != np.float32
        or embeddings.ndim != 2
        or embeddings.shape[0] != product_ids.size
        or embeddings.shape[1] == 0
    ):
        raise ValueError("Embedding shape or dtype mismatch.")

    # Work in batches to bound validation memory.
    for start in range(0, product_ids.size, 1024):
        norms = np.linalg.norm(embeddings[start : start + 1024], axis=1)
        if not np.allclose(norms, 1, rtol=0, atol=1e-5):
            raise ValueError("Index embeddings must be finite unit vectors.")


def save_index(
    path: Path,
    embeddings: np.ndarray,
    product_ids: np.ndarray,
    identity: dict,
    encoding_stats: dict,
) -> None:
    """Publish a complete index directory after writing all files beside it."""
    validate_index_arrays(embeddings, product_ids)
    if embeddings.shape[1] != identity["encoder"]["dimensions"]:
        raise ValueError("Embedding dimension mismatch.")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as temp:
        staging = Path(temp)
        np.save(staging / "embeddings.npy", embeddings, allow_pickle=False)
        np.save(staging / "product_ids.npy", product_ids, allow_pickle=False)
        metadata = {
            "format_version": 1,
            "identity": identity,
            "encoding": encoding_stats,
            "sha256": {
                name: fingerprint(staging / name) for name in ("embeddings.npy", "product_ids.npy")
            },
        }
        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=4) + "\n", encoding="utf-8"
        )
        staging.rename(path)


def load_index(
    path: Path,
    identity: dict,
    expected_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Load embeddings and IDs after checking provenance, integrity and alignment."""
    try:
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if metadata["format_version"] != 1 or metadata["identity"] != identity:
            raise ValueError("Embedding cache identity mismatch.")
        if not isinstance(metadata["encoding"], dict):
            raise TypeError("Invalid encoding metadata.")
        for name in ("embeddings.npy", "product_ids.npy"):
            if fingerprint(path / name) != metadata["sha256"][name]:
                raise ValueError(f"Embedding cache checksum mismatch for {name}.")
        embeddings = np.load(path / "embeddings.npy", allow_pickle=False)
        product_ids = np.load(path / "product_ids.npy", allow_pickle=False)
    except (OSError, KeyError, TypeError, EOFError) as error:
        raise ValueError(f"Incomplete or invalid embedding cache at {path}.") from error

    validate_index_arrays(embeddings, product_ids)
    if embeddings.shape[1] != identity["encoder"]["dimensions"]:
        raise ValueError("Embedding dimension mismatch.")
    if not np.array_equal(product_ids, expected_ids):
        raise ValueError("Product ID catalog order mismatch.")
    return embeddings, product_ids
