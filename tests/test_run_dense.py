import json
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from intelligent_product_search.data import fingerprint
from intelligent_product_search.retrieval.dense_config import catalog_cache_identity
from intelligent_product_search.retrieval.dense_persistence import save_index

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs/dense").glob("d[1-4]_*.json"))


@pytest.fixture
def runner():
    return run_path(str(ROOT / "scripts/run_dense.py"))["main"].__globals__


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda path: path.stem)
def test_dense_validation_cli(runner, tmp_path, monkeypatch, config_path):
    config = runner["load_config"](config_path)
    assert config["evaluation"] == {
        "split": "validation",
        "retrieval_depth": 500,
        "retrieval_cutoffs": [10, 20, 50, 100, 200, 500],
        "ranking_cutoffs": [5, 10, 20],
        "pool_sizes": [50, 100, 200, 500],
    }
    for filename in (
        "product.csv",
        "query.csv",
        "label.csv",
        "query_splits.csv",
        "split_config.json",
    ):
        (tmp_path / filename).write_text(filename, encoding="utf-8")
    ids = np.array([4, 9, 2], dtype=np.int64)
    products = pd.DataFrame({"product_id": ids})
    queries = pd.DataFrame(
        {
            "query_id": [20, 10, 5],
            "query_group_id": [20, 10, 5],
            "split": ["validation", "validation", "train"],
            "query": ["Oak desk", "Lamp", "Ignored training query"],
            "query_class": ["Desk", "Lighting", "Ignore"],
        }
    )
    labels = pd.DataFrame(
        {
            "query_id": [20, 10, 5],
            "product_id": [4, 9, 2],
            "label": ["Exact", "Exact", "Partial"],
        }
    )
    monkeypatch.setitem(runner, "load_dataset", lambda **_: (products, queries, labels))
    monkeypatch.setitem(runner, "collect_environment", lambda _: {"software": {}})

    index_root = tmp_path / "indexes"
    cache = index_root / config["config_id"]
    matrix = np.zeros((3, 384), dtype=np.float32)
    matrix[[0, 1, 2], [0, 1, 0]] = [1, 1, -1]
    identity = catalog_cache_identity(config, fingerprint(tmp_path / "product.csv"))
    save_index(cache, matrix, ids, identity, {"encoding_seconds": 12.0})
    metadata_before = (cache / "metadata.json").read_bytes()
    calls = []

    class Encoder:
        model = SimpleNamespace(parameters=lambda: (), buffers=lambda: ())

        def encode_queries(self, texts):
            assert len(texts) == 1
            query = texts[0]
            assert query in ("Lamp", "Oak desk")
            calls.append(query)
            return matrix[[1 if query == "Lamp" else 0]]

        def encode_documents(self, texts):
            pytest.fail("The runner attempted to encode documents.")

    def factory(settings, *, device):
        assert settings == config["encoder"]
        assert device == "cpu"
        return Encoder()

    monkeypatch.setitem(runner, "make_encoder", factory)
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_dense.py",
            "--config",
            str(config_path),
            "--data-dir",
            str(tmp_path),
            "--splits-dir",
            str(tmp_path),
            "--indexes-dir",
            str(index_root),
            "--output-dir",
            str(output),
        ],
    )
    runner["main"]()
    assert calls[:2] == ["Lamp", "Oak desk"]
    assert len(calls) == 2 + 10 + 5 * 2
    assert (cache / "metadata.json").read_bytes() == metadata_before
    assert {file.name for file in output.iterdir()} == {
        "config.json",
        "dataset.json",
        "environment.json",
        "predictions.csv",
        "query_metrics.csv",
        "aggregate_metrics.csv",
        "retrieval_summary.json",
        "benchmark.json",
        "latency.csv",
    }
    predictions = pd.read_csv(output / "predictions.csv")
    assert predictions.columns.tolist() == ["query_id", "product_id", "rank", "score"]
    assert predictions["query_id"].tolist() == [10, 10, 10, 20, 20, 20]
    assert predictions["product_id"].tolist() == [9, 2, 4, 4, 9, 2]
    assert predictions["score"].tolist() == [1, 0, 0, 1, 0, -1]
    assert predictions["rank"].tolist() == [1, 2, 3] * 2
    assert json.loads((output / "config.json").read_text()) == config
    metrics = pd.read_csv(output / "query_metrics.csv")
    assert set(metrics["query_id"]) == {10, 20}
    assert set(metrics["split"]) == {"validation"}
    benchmark = json.loads((output / "benchmark.json").read_text())
    assert benchmark["catalog_cache_reused"]
    assert benchmark["index_build_seconds"] is None
    assert benchmark["catalog_encoding"]["encoding_seconds"] == 12.0
    assert benchmark["latency"]["n_measurements"] == 10
    latency = pd.read_csv(output / "latency.csv")
    assert latency.columns.tolist() == ["pass", "query_id", "latency_ms"]
    assert latency["query_id"].tolist() == [10, 20] * 5
    with pytest.raises(FileExistsError):
        runner["main"]()

    if config["config_id"] == "d3_e5_f5":
        second_output = tmp_path / "interrupted"
        monkeypatch.setattr(sys, "argv", [*sys.argv[:-1], str(second_output)])
        to_csv = pd.DataFrame.to_csv

        def fail_final_write(frame, path, **kwargs):
            if path.name == "latency.csv":
                raise OSError("disk write failed")
            to_csv(frame, path, **kwargs)

        monkeypatch.setattr(pd.DataFrame, "to_csv", fail_final_write)
        with pytest.raises(OSError, match="disk write failed"):
            runner["main"]()
        assert not second_output.exists()
        assert not list(tmp_path.glob(".interrupted-*"))
        assert (output / "predictions.csv").is_file()


def test_dense_rejects_nonvalidation_before_loading(runner, tmp_path, monkeypatch):
    config = runner["load_config"](CONFIGS[0])
    config["evaluation"]["split"] = "test"
    monkeypatch.setitem(runner, "load_dataset", lambda **_: pytest.fail("dataset loaded"))
    with pytest.raises(ValueError, match="Only validation"):
        runner["run_experiment"](config, tmp_path, tmp_path, tmp_path, tmp_path / "output")


def test_dense_rejects_invalid_cache_before_encoder_start(runner, tmp_path, monkeypatch):
    config = runner["load_config"](CONFIGS[0])
    products = pd.DataFrame({"product_id": [1]})
    queries = pd.DataFrame({"query_id": [1], "split": ["validation"], "query": ["Oak desk"]})
    labels = pd.DataFrame({"query_id": [1], "product_id": [1], "label": ["Exact"]})
    monkeypatch.setitem(runner, "load_dataset", lambda **_: (products, queries, labels))
    monkeypatch.setitem(runner, "fingerprint", lambda _: "catalog")
    monkeypatch.setitem(runner, "make_encoder", lambda *_, **__: pytest.fail("encoder loaded"))
    with pytest.raises(ValueError, match="Incomplete or invalid embedding cache"):
        runner["run_experiment"](config, tmp_path, tmp_path, tmp_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()
