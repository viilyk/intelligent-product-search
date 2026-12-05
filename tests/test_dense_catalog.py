import json
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from intelligent_product_search.retrieval.dense_persistence import (
    load_index,
    normalize_embeddings,
    save_index,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner():
    return run_path(str(ROOT / "scripts/encode_catalog.py"))["main"].__globals__


def test_dense_configs(runner):
    configs = [
        runner["load_config"](path)
        for path in sorted((ROOT / "configs/dense").glob("d[12]_*.json"))
    ]
    assert [c["representation"]["id"] for c in configs] == ["F1", "F2", "F2", "F2", "F2"]
    assert configs[0]["encoder"] == configs[3]["encoder"]
    assert len({c["encoder"]["checkpoint"] for c in configs[1:]}) == 4
    for config in configs:
        assert config["encoding"]["device"] == "cpu"
        assert config["encoding"]["batch_size"] == 16
    by_id = {c["config_id"]: c["encoder"] for c in configs}
    assert by_id["d2_e5_f2"]["document_prefix"] == "passage: "
    assert by_id["d2_e5_f2"]["query_prefix"] == "query: "
    assert by_id["d2_bge_f2"]["pooling"] == "cls"
    assert by_id["d2_bge_f2"]["document_prefix"] == ""
    assert by_id["d2_bge_f2"]["query_prefix"].startswith("Represent this sentence")
    assert by_id["d2_msmarco_f2"]["max_length"] == 384


@pytest.mark.parametrize(
    "override",
    [
        {"encoding": {"device": "cuda", "batch_size": 16}},
        {"config_id": "../outside"},
        {"representation": {"id": "F2", "fields": ["product_description", "product_name"]}},
    ],
)
def test_config_rejects_invalid_settings(runner, tmp_path, override):
    config = runner["load_config"](ROOT / "configs/dense/d2_minilm_f2.json")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config | override))
    with pytest.raises(ValueError):
        runner["load_config"](path)


@pytest.mark.parametrize("row", [[0, 0], [1, np.nan], [1, np.inf]])
def test_normalization_rejects_invalid_rows(row):
    with pytest.raises(ValueError, match="finite, nonzero"):
        normalize_embeddings(np.array([row], dtype=np.float32))


@pytest.fixture
def cache(tmp_path):
    path = tmp_path / "catalog"
    ids = np.array([4, 1], dtype=np.int64)
    vectors = normalize_embeddings(np.array([[3, 4], [-1, 0]], dtype=np.float32))
    identity = {"catalog_sha256": "hash", "encoder": {"dimensions": 2, "revision": "pinned"}}
    save_index(path, vectors, ids, identity, {"encoding_seconds": 1})
    return path, vectors, ids, identity


def test_index_round_trip_and_alignment(cache):
    path, vectors, ids, identity = cache
    loaded_vectors, loaded_ids = load_index(path, identity, ids)
    np.testing.assert_array_equal(loaded_ids, ids)
    np.testing.assert_array_equal(loaded_vectors, vectors)
    np.testing.assert_allclose(loaded_vectors, [[0.6, 0.8], [-1, 0]])
    assert loaded_vectors.dtype == np.float32
    with pytest.raises(ValueError, match="order mismatch"):
        load_index(path, identity, ids[::-1])
    with pytest.raises(FileExistsError):
        save_index(path, vectors, ids, identity, {})


@pytest.mark.parametrize(
    "change",
    [
        {"catalog_sha256": "another catalog"},
        {"encoder": {"dimensions": 2, "revision": "another revision"}},
    ],
)
def test_index_rejects_identity_mismatch(cache, change):
    path, _, ids, identity = cache
    with pytest.raises(ValueError, match="identity mismatch"):
        load_index(path, identity | change, ids)


@pytest.mark.parametrize("filename", ["metadata.json", "product_ids.npy", "embeddings.npy"])
def test_index_rejects_missing_file(cache, filename):
    path, _, ids, identity = cache
    (path / filename).unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        load_index(path, identity, ids)


def test_index_rejects_modified_payload(cache):
    path, vectors, ids, identity = cache
    np.save(path / "embeddings.npy", vectors[::-1])
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_index(path, identity, ids)


def test_save_failure_never_publishes_partial_cache(cache, monkeypatch):
    path, vectors, ids, identity = cache
    target = path.with_name("new-catalog")
    original_save = np.save

    def fail_second_file(file, *args, **kwargs):
        if file.name == "product_ids.npy":
            raise OSError("disk write failed")
        original_save(file, *args, **kwargs)

    monkeypatch.setattr(np, "save", fail_second_file)
    with pytest.raises(OSError, match="disk write failed"):
        save_index(target, vectors, ids, identity, {})
    assert not target.exists()
    assert list(path.parent.iterdir()) == [path]


def test_catalog_cli_batches_and_resumes_after_failure(runner, tmp_path, monkeypatch, capsys):
    ids = np.arange(30, 13, -1, dtype=np.int64)
    products = pd.DataFrame(
        {
            "product_id": ids,
            "product_name": [f"Product {i}" for i in ids],
            "product_description": ["In stock"] * 16 + [None],
        }
    )
    configs = ROOT / "configs/dense"
    output = tmp_path / "indexes"
    calls = []
    batches = []

    class StubEncoder:
        def encode_documents(self, texts):
            batches.append(list(texts))
            vectors = np.zeros((len(texts), 384), dtype=np.float32)
            vectors[:, 0] = [float(text.split()[1]) for text in texts]
            vectors[:, 1] = 4
            return vectors

    def factory(settings, *, device):
        assert device == "cpu"
        calls.append(settings["checkpoint"])
        if settings["checkpoint"] == "intfloat/e5-small-v2":
            assert (output / "d1_minilm_f1" / "metadata.json").is_file()
            raise RuntimeError("model unavailable")
        return StubEncoder()

    monkeypatch.setitem(
        sys.modules,
        "intelligent_product_search.retrieval.encoder",
        SimpleNamespace(make_encoder=factory),
    )
    raw = tmp_path / "product.csv"
    raw.write_text("test catalog")
    monkeypatch.setitem(runner, "load_dataset", lambda *_: (products, None, None))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "encode_catalog.py",
            "--data-dir",
            str(tmp_path),
            "--output-dir",
            str(output),
            "--config",
            str(configs / "d1_minilm_f1.json"),
            "--config",
            str(configs / "d2_e5_f2.json"),
            "--config",
            str(configs / "d2_minilm_f2.json"),
        ],
    )

    assert runner["main"]() == 1
    assert len(calls) == 3
    assert list(map(len, batches)) == [16, 1, 16, 1]
    assert batches[0][0] == "Product 30"
    assert batches[2][0] == "Product 30 In stock"
    assert batches[3] == ["Product 14"]
    assert not (output / "d2_e5_f2").exists()
    for config_id in ("d1_minilm_f1", "d2_minilm_f2"):
        path = output / config_id
        metadata = json.loads((path / "metadata.json").read_text())
        embeddings, loaded_ids = load_index(path, metadata["identity"], ids)
        np.testing.assert_array_equal(loaded_ids, ids)
        np.testing.assert_allclose(embeddings[:, 0] / embeddings[:, 1], ids / 4)

    assert runner["main"]() == 1
    assert len(calls) == 4
    assert len(batches) == 4
    captured = capsys.readouterr()
    assert captured.out.count("reused validated cache") == 2
    assert "model unavailable" in captured.err


@pytest.mark.parametrize(
    ("name", "source", "expected_text"),
    [
        ("d3_e5_f5", "d2_e5_f2", "Desk Solid oak Color Brown Width 24"),
        ("d3_minilm_f5", "d2_minilm_f2", "Desk Solid oak Color Brown Width 24"),
        ("d4_e5_f4", "d2_e5_f2", "Desk Furniture Office Home Desks"),
        ("d4_e5_f7", "d2_e5_f2", "Desk Solid oak Furniture Office Home Desks"),
        ("d4_e5_f6", "d2_e5_f2", "Desk Solid oak Color Brown Width 24 Furniture Office Home Desks"),
    ],
)
def test_rich_catalog_config_serialization_and_cache_reuse(
    runner, tmp_path, name, source, expected_text
):
    configs = ROOT / "configs/dense"
    config = runner["load_config"](configs / f"{name}.json")
    baseline = runner["load_config"](configs / f"{source}.json")
    for key in ("encoder", "encoding", "evaluation", "query_representation"):
        assert config[key] == baseline[key]
    products = pd.DataFrame(
        {
            "product_id": [3],
            "product_name": ["Desk"],
            "product_description": ["Solid oak"],
            "product_features": ["Color: Brown|Width: 24"],
            "product_class": ["Furniture|Office"],
            "category hierarchy": ["Home / Desks"],
        }
    )
    calls = []

    def factory(settings, *, device):
        assert settings == baseline["encoder"]
        assert device == "cpu"

        def encode_documents(texts):
            calls.extend(texts)
            return np.ones((len(texts), settings["dimensions"]), dtype=np.float32)

        return SimpleNamespace(encode_documents=encode_documents)

    for _ in range(2):
        runner["encode_catalog"](config, products, "fixture", tmp_path, factory)
    assert calls == [expected_text]
