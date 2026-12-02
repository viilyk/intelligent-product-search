import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from runpy import run_path
from shutil import copyfile

import pandas as pd
import pytest

from intelligent_product_search.data import (
    build_query_groups,
    clean_relevance_labels,
    fingerprint,
    load_dataset,
    load_wands,
    validate_fingerprints,
    validate_query_splits,
    validate_raw_data,
    validate_split_sizes,
)

ROOT = Path(__file__).resolve().parents[1]
WANDS_FILES = {
    "product.csv": "product_id\tproduct_name\n10\tDining chair, oak\n",
    "query.csv": "query_id\tquery\n1\toak chair\n",
    "label.csv": "id\tquery_id\tproduct_id\tlabel\n20\t1\t10\tExact\n",
}
SPLIT_ARTIFACTS = ("query_splits.csv", "split_summary.csv", "split_config.json")
JUDGMENT_COLUMNS = ["id", "query_id", "product_id", "label"]


@pytest.fixture
def wands_dir(tmp_path):
    for filename, content in WANDS_FILES.items():
        (tmp_path / filename).write_text(content, encoding="utf-8")
    return tmp_path


def test_load_wands_reads_tsv_in_products_queries_labels_order(wands_dir):
    products, queries, labels = load_wands(wands_dir)

    pd.testing.assert_frame_equal(
        products, pd.DataFrame({"product_id": [10], "product_name": ["Dining chair, oak"]})
    )
    pd.testing.assert_frame_equal(queries, pd.DataFrame({"query_id": [1], "query": ["oak chair"]}))
    pd.testing.assert_frame_equal(
        labels, pd.DataFrame([(20, 1, 10, "Exact")], columns=JUDGMENT_COLUMNS)
    )


@pytest.mark.parametrize("filename", WANDS_FILES)
def test_load_wands_requires_all_files(wands_dir, filename):
    (wands_dir / filename).unlink()

    with pytest.raises(FileNotFoundError) as error:
        load_wands(wands_dir)

    assert Path(error.value.filename) == wands_dir / filename


@pytest.fixture
def raw_frames():
    return {
        "products": pd.DataFrame({"product_id": [10, 11], "product_name": ["Chair", "Table"]}),
        "queries": pd.DataFrame({"query_id": [1, 2], "query": ["oak chair", "side table"]}),
        "labels": pd.DataFrame(
            [(20, 1, 10, "Exact"), (21, 2, 11, "Partial"), (22, 1, 11, "Irrelevant")],
            columns=JUDGMENT_COLUMNS,
        ),
    }


def test_validate_raw_data_accepts_optional_columns(raw_frames):
    raw_frames["products"]["product_description"] = ["Oak", None]
    raw_frames["queries"]["query_class"] = [None, "Furniture"]
    raw_frames["labels"]["source"] = "review"

    validate_raw_data(**raw_frames)


def test_validate_raw_data_accepts_redundant_and_conflicting_judgments(raw_frames):
    additional = pd.DataFrame(
        [(23, 1, 10, "Exact"), (24, 1, 10, "Partial")], columns=JUDGMENT_COLUMNS
    )
    raw_frames["labels"] = pd.concat([raw_frames["labels"], additional], ignore_index=True)

    validate_raw_data(**raw_frames)


@pytest.mark.parametrize(
    "table,column",
    [
        ("products", "product_id"),
        ("products", "product_name"),
        ("queries", "query_id"),
        ("queries", "query"),
        ("labels", "id"),
        ("labels", "query_id"),
        ("labels", "product_id"),
        ("labels", "label"),
    ],
)
def test_validate_raw_data_requires_columns(raw_frames, table, column):
    raw_frames[table] = raw_frames[table].drop(columns=column)

    with pytest.raises(ValueError, match=rf"Missing required columns in {table}.*'{column}'"):
        validate_raw_data(**raw_frames)


@pytest.mark.parametrize(
    "table,key", [("products", "product_id"), ("queries", "query_id"), ("labels", "id")]
)
@pytest.mark.parametrize("problem", ["Missing", "Duplicate"])
def test_validate_raw_data_requires_present_unique_primary_keys(raw_frames, table, key, problem):
    frame = raw_frames[table]
    frame.loc[0, key] = None if problem == "Missing" else frame.loc[1, key]

    with pytest.raises(ValueError, match=rf"{problem} {key} in {table}"):
        validate_raw_data(**raw_frames)


@pytest.mark.parametrize("table,column", [("products", "product_name"), ("queries", "query")])
@pytest.mark.parametrize(
    "value,message", [(None, "Missing values"), ("", "Empty strings"), (" \t", "Empty strings")]
)
def test_validate_raw_data_requires_nonblank_text(raw_frames, table, column, value, message):
    raw_frames[table].loc[0, column] = value

    with pytest.raises(ValueError, match=rf"{message} in {column}"):
        validate_raw_data(**raw_frames)


@pytest.mark.parametrize("value", ["Relevant", None])
def test_validate_raw_data_rejects_bad_relevance_labels(raw_frames, value):
    raw_frames["labels"].loc[0, "label"] = value

    with pytest.raises(ValueError, match="Invalid relevance labels"):
        validate_raw_data(**raw_frames)


@pytest.mark.parametrize("key", ["query_id", "product_id"])
@pytest.mark.parametrize("value", [None, 999], ids=["missing", "unknown"])
def test_validate_raw_data_requires_known_foreign_keys(raw_frames, key, value):
    raw_frames["labels"].loc[0, key] = value

    with pytest.raises(ValueError, match=rf"Missing or unknown {key} in labels"):
        validate_raw_data(**raw_frames)


@pytest.mark.parametrize(
    "rows,retained_rows",
    [
        pytest.param([(99, 1, 10, "Exact"), (42, 2, 10, "Partial")], [0, 1], id="valid"),
        pytest.param([(99, 1, 10, "Exact"), (42, 1, 10, "Exact")], [0], id="redundant"),
        pytest.param([(99, 1, 10, "Exact"), (42, 1, 10, "Partial")], [], id="conflicting"),
        pytest.param(
            [
                (99, 1, 10, "Exact"),
                (42, 1, 11, "Irrelevant"),
                (17, 1, 10, "Exact"),
                (81, 1, 10, "Partial"),
                (32, 2, 10, "Exact"),
            ],
            [1, 4],
            id="redundant-and-conflicting",
        ),
        pytest.param([], [], id="empty"),
    ],
)
def test_clean_relevance_labels(rows, retained_rows):
    labels = pd.DataFrame(rows, columns=JUDGMENT_COLUMNS)
    original = labels.copy(deep=True)
    expected = original.iloc[retained_rows]

    cleaned = clean_relevance_labels(labels)

    pd.testing.assert_frame_equal(cleaned, expected)
    pd.testing.assert_frame_equal(labels, original)
    pd.testing.assert_frame_equal(clean_relevance_labels(cleaned), expected)


@pytest.fixture
def fixed_splits():
    # The reviewed pairs come from split_config.json. Queries 1 and 2 are singletons.
    return pd.DataFrame(
        [
            (26, 26, "train"),
            (151, 26, "train"),
            (81, 81, "validation"),
            (137, 81, "validation"),
            (93, 93, "train"),
            (388, 93, "train"),
            (419, 419, "test"),
            (449, 419, "test"),
            (1, 1, "train"),
            (2, 2, "test"),
        ],
        columns=["query_id", "query_group_id", "split"],
    )


@pytest.mark.parametrize("reverse", [False, True], ids=["original", "reversed"])
def test_build_query_groups(fixed_splits, reverse):
    expected = fixed_splits[["query_id", "query_group_id"]]
    if reverse:
        expected = expected.iloc[::-1]

    pd.testing.assert_frame_equal(build_query_groups(expected[["query_id"]]), expected)


@pytest.mark.parametrize("missing", [26, 151])
def test_build_query_groups_requires_reviewed_members(fixed_splits, missing):
    queries = fixed_splits.loc[fixed_splits["query_id"].ne(missing), ["query_id"]]

    with pytest.raises(ValueError, match=rf"Missing reviewed query group members: \[{missing}\]"):
        build_query_groups(queries)


def test_validate_query_splits_accepts_valid_assignments(fixed_splits):
    validate_query_splits(fixed_splits[["query_id"]], fixed_splits.iloc[::-1])


@pytest.mark.parametrize("column", ["query_id", "query_group_id", "split"])
def test_validate_query_splits_requires_columns(fixed_splits, column):
    with pytest.raises(ValueError, match=rf"Missing split columns.*'{column}'"):
        validate_query_splits(fixed_splits[["query_id"]], fixed_splits.drop(columns=column))


@pytest.mark.parametrize("column", ["query_id", "query_group_id", "split"])
def test_validate_query_splits_requires_values(fixed_splits, column):
    queries = fixed_splits[["query_id"]].copy()
    fixed_splits.loc[0, column] = None

    with pytest.raises(ValueError, match="Missing values in split assignments"):
        validate_query_splits(queries, fixed_splits)


@pytest.mark.parametrize(
    "column,value,message",
    [
        pytest.param("query_id", 151, "Duplicate query IDs", id="duplicate-query"),
        pytest.param("split", "dev", "Unexpected split names", id="invalid-split"),
        pytest.param("query_group_id", 151, "Query group assignments differ", id="wrong-group"),
        pytest.param("split", "test", "A query group crosses multiple splits", id="crossing-group"),
    ],
)
def test_validate_query_splits_rejects_invalid_assignment(fixed_splits, column, value, message):
    queries = fixed_splits[["query_id"]].copy()
    fixed_splits.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        validate_query_splits(queries, fixed_splits)


@pytest.mark.parametrize("problem", ["missing", "unknown"])
def test_validate_query_splits_requires_exact_query_coverage(fixed_splits, problem):
    queries = fixed_splits[["query_id"]]
    assignments = fixed_splits.iloc[1:].copy()
    if problem == "unknown":
        unknown = pd.DataFrame([(999, 999, "train")], columns=fixed_splits.columns)
        assignments = pd.concat([fixed_splits, unknown], ignore_index=True)

    with pytest.raises(ValueError, match="Split assignments do not match dataset queries"):
        validate_query_splits(queries, assignments)


def test_validate_split_sizes_rejects_incorrect_counts(fixed_splits):
    labels = pd.DataFrame(
        [(20, 1, 10, "Exact"), (21, 2, 11, "Partial"), (22, 81, 10, "Irrelevant")],
        columns=JUDGMENT_COLUMNS,
    )

    with pytest.raises(ValueError, match="Unexpected counts for train"):
        validate_split_sizes(fixed_splits, labels)


def test_fingerprint_uses_sha256(tmp_path):
    path = tmp_path / "input.txt"
    path.write_bytes(b"abc")

    assert fingerprint(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.fixture
def fingerprint_dirs(wands_dir):
    splits_dir = wands_dir / "splits"
    splits_dir.mkdir()
    config = {
        "input_sha256": {
            f"data/raw/wands/{filename}": hashlib.sha256(content.encode("utf-8")).hexdigest()
            for filename, content in WANDS_FILES.items()
        }
    }
    (splits_dir / "split_config.json").write_text(json.dumps(config), encoding="utf-8")
    return wands_dir, splits_dir


@pytest.mark.parametrize("filename", WANDS_FILES)
def test_validate_fingerprints_detects_modified_raw_file(fingerprint_dirs, filename):
    data_dir, splits_dir = fingerprint_dirs
    (data_dir / filename).write_text(WANDS_FILES[filename] + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=rf"Fingerprint mismatch for {Path(filename).stem}\.csv"):
        validate_fingerprints(data_dir, splits_dir)


def test_validate_fingerprints_detects_modified_fixed_assignments(fingerprint_dirs):
    data_dir, splits_dir = fingerprint_dirs
    source = ROOT / "data/splits/query_splits.csv"
    if not source.is_file():
        pytest.skip("The fixed query_splits.csv artifact is unavailable")

    assignments = splits_dir / source.name
    copyfile(source, assignments)
    validate_fingerprints(data_dir, splits_dir)

    content = assignments.read_bytes()
    assignments.write_bytes(content.replace(b"0,0,validation", b"0,0,test", 1))
    with pytest.raises(ValueError, match="Fixed query split assignments have changed"):
        validate_fingerprints(data_dir, splits_dir)


class TestWandsIntegration:
    @pytest.fixture(scope="class")
    @classmethod
    def dataset(cls, wands_paths):
        return load_dataset(*wands_paths)

    @pytest.fixture(scope="class")
    @classmethod
    def wands_paths(cls):
        data_dir = ROOT / "data/raw/wands"
        splits_dir = ROOT / "data/splits"
        required = [
            *(data_dir / filename for filename in WANDS_FILES),
            splits_dir / "query_splits.csv",
            splits_dir / "split_config.json",
        ]
        missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
        if missing:
            pytest.skip(f"Missing WANDS integration inputs: {', '.join(missing)}")

        return data_dir, splits_dir

    def test_dataset_sizes_and_complete_catalog(self, dataset):
        products, queries, labels = dataset
        data_dir = ROOT / "data/raw/wands"
        raw_products = pd.read_csv(data_dir / "product.csv", sep="\t")
        raw_queries = pd.read_csv(data_dir / "query.csv", sep="\t", usecols=["query_id"])
        labels_by_pair = defaultdict(set)
        with (data_dir / "label.csv").open(encoding="utf-8", newline="") as file:
            raw_rows = list(csv.DictReader(file, delimiter="\t"))
        for row in raw_rows:
            pair = (int(row["query_id"]), int(row["product_id"]))
            labels_by_pair[pair].add(row["label"])
        expected = {
            (*pair, next(iter(grades)))
            for pair, grades in labels_by_pair.items()
            if len(grades) == 1
        }

        assert (len(raw_products), len(raw_queries), len(raw_rows)) == (42_994, 480, 233_448)
        pd.testing.assert_frame_equal(products, raw_products)
        assert len(queries) == 480
        assert len(labels) == 231_859
        assert not labels.duplicated(["query_id", "product_id"]).any()
        assert set(labels[JUDGMENT_COLUMNS[1:]].itertuples(index=False, name=None)) == expected

    @pytest.mark.parametrize(
        "split,expected_counts,expected_eligible",
        [
            ("train", (289, 286, 149_524), (228, 288)),
            ("validation", (96, 95, 40_426), (76, 96)),
            ("test", (95, 95, 41_909), (75, 95)),
        ],
    )
    def test_split_counts_match_protocol(self, dataset, split, expected_counts, expected_eligible):
        _, queries, labels = dataset
        assigned = queries.loc[queries["split"].eq(split)]
        judgments = labels.loc[labels["query_id"].isin(assigned["query_id"])]

        actual_counts = (len(assigned), assigned["query_group_id"].nunique(), len(judgments))
        assert actual_counts == expected_counts
        # Strict eligibility requires Exact. Broad and full/oracle NDCG require any positive.
        strict = judgments.loc[judgments["label"].eq("Exact"), "query_id"].nunique()
        broad = judgments.loc[judgments["label"].isin(["Exact", "Partial"]), "query_id"].nunique()
        assert (strict, broad) == expected_eligible

    def test_retains_query_366_without_positive_judgments(self, dataset):
        _, queries, labels = dataset

        assert queries.loc[queries["query_id"].eq(366), "split"].tolist() == ["train"]
        query_labels = labels.loc[labels["query_id"].eq(366), "label"]
        assert set(query_labels) == {"Irrelevant"}

    def test_regenerates_canonical_splits_in_external_directories(
        self, wands_paths, tmp_path, capsys
    ):
        _, canonical_dir = wands_paths
        summary_path = canonical_dir / "split_summary.csv"
        if not summary_path.is_file():
            pytest.skip("The fixed split_summary.csv artifact is unavailable")

        assert not tmp_path.resolve().is_relative_to(ROOT)
        generator = run_path(str(ROOT / "scripts/create_splits.py"))
        canonical = {name: (canonical_dir / name).read_bytes() for name in SPLIT_ARTIFACTS}
        first = tmp_path / "first"
        first.mkdir()
        for output_dir in (first, tmp_path / "second"):
            generator["main"](["--output-dir", str(output_dir)])
            assert f"Artifacts written to {output_dir.resolve()}" in capsys.readouterr().out
            assert {name: (output_dir / name).read_bytes() for name in SPLIT_ARTIFACTS} == canonical

        queries, judgments, _ = generator["load_prepared_data"]()
        inputs = generator["build_query_inputs"](queries, judgments)
        folds = generator["assign_folds"](inputs)
        assert set(folds) == set(range(5))
        assert inputs.assign(fold=folds).groupby("query_group_id")["fold"].nunique().eq(1).all()

        # A partial directory containing only the last artifact must also be protected.
        partial = tmp_path / "partial"
        partial.mkdir()
        existing = partial / "split_config.json"
        existing.write_bytes(b"existing artifact\n")
        for output_dir, artifact in ((first, "query_splits.csv"), (partial, existing.name)):
            before = {path.name: path.read_bytes() for path in output_dir.iterdir()}
            message = rf"Split artifact already exists: .*{artifact}"
            with pytest.raises(FileExistsError, match=message):
                generator["main"](["--output-dir", str(output_dir)])
            assert {path.name: path.read_bytes() for path in output_dir.iterdir()} == before
