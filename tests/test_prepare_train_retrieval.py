import csv
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def runner():
    return run_path(str(ROOT / "scripts/prepare_train_retrieval.py"))["main"].__globals__


def test_train_export_preserves_ranks_labels_and_resumes(runner, tmp_path, monkeypatch):
    queries = pd.DataFrame(
        {
            "query_id": [20, 1, 10, 2],
            "split": ["validation", "train", "test", "train"],
            "query": ["validation", "first", "test", "second"],
        }
    )
    labels = pd.DataFrame(
        {
            "query_id": [1, 1, 1, 1, 2, 20, 10],
            "product_id": [30, 20, 10, 60, 10, 50, 40],
            "label": [
                "Exact",
                "Partial",
                "Irrelevant",
                "Irrelevant",
                "Irrelevant",
                "Exact",
                "Exact",
            ],
        }
    )
    train, qrels = runner["training_inputs"](queries, labels)
    assert [query["query_id"] for query in train] == [1, 2]
    assert set(qrels) == {1, 2}

    ids = np.array([50, 30, 20, 10, 60])
    config = {"config_id": "synthetic", "method": "bm25"}
    args = SimpleNamespace(
        output_dir=tmp_path, indexes_dir=tmp_path, pool_size=4, judged_scores=True
    )
    calls = []
    interrupted = True

    def score(query):
        calls.append(query)
        if query == "second" and interrupted:
            raise OSError("interrupted")
        return np.array([4.0, 3.0, 2.0, 2.0, 0.0])

    monkeypatch.setitem(
        runner,
        "build_retriever",
        lambda *_: SimpleNamespace(
            index=SimpleNamespace(product_ids=ids),
            score=score,
        ),
    )
    inputs = (
        config,
        pd.DataFrame({"product_id": ids}),
        train,
        qrels,
        {"product.csv": "fixture"},
        args,
    )
    with pytest.raises(OSError, match="interrupted"):
        runner["prepare_retriever"](*inputs)
    first = tmp_path / "synthetic/queries/1"
    before = (first / "candidates.csv").read_bytes()
    assert not (tmp_path / "synthetic/queries/2").exists()
    assert not (tmp_path / "synthetic/summary.json").exists()

    interrupted = False
    summary, negatives = runner["prepare_retriever"](*inputs)
    assert calls == ["first", "second", "second"]
    assert before == (first / "candidates.csv").read_bytes()
    assert summary["reused_query_artifacts"] == 1
    assert summary["negative_query_coverage"] == 1
    assert negatives == {(1, 10), (2, 10)}
    assert summary["relevance_distribution"] == {
        "Exact": 1,
        "Partial": 1,
        "Irrelevant": 2,
        "Unjudged": 4,
    }

    with (first / "candidates.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [
        (int(r["product_id"]), int(r["rank"]), float(r["score"]), r["relevance_label"])
        for r in rows
    ] == [
        (50, 1, 4.0, "Unjudged"),
        (30, 2, 3.0, "Exact"),
        (10, 3, 2.0, "Irrelevant"),
        (20, 4, 2.0, "Partial"),
    ]
    with (first / "judged_scores.csv").open(newline="") as file:
        judged = list(csv.DictReader(file))
    assert len(judged) == 4 and all("rank" not in row for row in judged)
    assert [(r["score"], r["relevance_label"]) for r in judged if r["product_id"] == "60"] == [
        ("0.0", "Irrelevant"),
    ]

    (first / "candidates.csv").write_bytes(before + b"bad")
    with pytest.raises(ValueError, match="Invalid query artifact"):
        runner["prepare_retriever"](*inputs)


def test_confirmed_negative_overlap_is_query_specific(runner):
    rows = runner["summarize_overlap"]({"a": {(1, 5), (2, 7)}, "b": {(1, 5), (3, 7)}})
    assert rows == [
        {
            "retriever_a": "a",
            "retriever_b": "b",
            "shared_query_product_pairs": 1,
            "union_query_product_pairs": 3,
            "jaccard": 1 / 3,
            "queries_with_shared_confirmed_irrelevant": 1,
        }
    ]


def test_default_dense_configs_follow_saved_primary_scores(runner):
    configs = runner["DEFAULT_CONFIGS"]
    assert configs[:2] == ("sparse/s3_bm25_f4_p5b.json", "sparse/s3_bm25_f6_v_p5b.json")
    assert configs[2:] == ("dense/d4_e5_f6.json", "dense/d1_minilm_f1.json")


def test_cli_default_output_is_under_results(runner, tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(runner, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["prepare_train_retrieval.py"])
    monkeypatch.setitem(runner, "load_config", lambda path: {"config_id": path.stem})
    monkeypatch.setitem(runner, "load_dataset", lambda *_: (None, None, None))
    monkeypatch.setitem(runner, "training_inputs", lambda *_: ([], {}))
    monkeypatch.setitem(runner, "fingerprint", lambda _: "fixture")
    paths = []

    def prepare(*args):
        paths.append(args[-1].output_dir)
        return {}, set()

    monkeypatch.setitem(runner, "prepare_retriever", prepare)
    assert runner["main"]() == 0
    assert paths == [tmp_path / "results/train_retrieval"] * 4
    assert (tmp_path / "results/train_retrieval/summary.json").is_file()
