import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from intelligent_product_search.data import (
    EQUIVALENT_QUERY_PAIRS,
    RELEVANCE_LABELS,
    build_query_groups,
    clean_relevance_labels,
    fingerprint,
    load_wands,
    validate_dataset_version,
    validate_raw_data,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/wands"
OUTPUT_DIR = ROOT / "data/splits"

# Reviewed equivalent pairs in the EDA notebook's Final Query Groups section.
EXACT_MINIMUMS = [0, 1, 5, 50]
EXACT_STRATA = ["no_exact", "few_exact", "moderate_exact", "many_exact"]
STRATUM_COLUMNS = [
    f"{stratum}_irrelevant_{presence}"
    for stratum in EXACT_STRATA
    for presence in ("absent", "present")
]
EXPECTED_STRATUM_COUNTS = [24, 77, 10, 93, 17, 123, 6, 130]
FOLD_TO_SPLIT = ["train", "train", "train", "validation", "test"]
RANDOM_STATE = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_prepared_data():
    paths = {
        name: DATA_DIR / f"{name}.csv"
        for name in ("query", "product", "label")
    }

    fingerprints = {
        str(path.relative_to(ROOT)): fingerprint(path)
        for path in paths.values()
    }

    products, queries, labels = load_wands(DATA_DIR)

    validate_raw_data(products, queries, labels)

    labels_clean = clean_relevance_labels(labels)

    validate_dataset_version(
        products, queries, labels, labels_clean
    )

    return queries, labels_clean, fingerprints


def build_query_inputs(queries, judgments):
    groups = build_query_groups(queries)

    query_inputs = (
        queries.merge(
            groups,
            on="query_id",
            validate="one_to_one",
        )
        .set_index("query_id")
        .sort_index()
    )

    group_sizes = query_inputs["query_group_id"].value_counts()
    require(
        group_sizes.value_counts().to_dict() == {1: 472, 2: 4},
        "Unexpected group sizes.",
    )

    counts = pd.crosstab(
        judgments["query_id"],
        judgments["label"],
    ).reindex(
        index=query_inputs.index,
        columns=RELEVANCE_LABELS,
        fill_value=0,
    )

    query_inputs = query_inputs.join(counts)
    query_inputs["total_judgments"] = counts.sum(axis=1)

    exact_bin = (
        np.searchsorted(EXACT_MINIMUMS, counts["Exact"], side="right") - 1
    )

    query_inputs["stratum"] = (
        2 * exact_bin + counts["Irrelevant"].gt(0).astype(int)
    )

    require(
        np.bincount(
            query_inputs["stratum"],
            minlength=len(STRATUM_COLUMNS),
        ).tolist() == EXPECTED_STRATUM_COUNTS,
        "Composite stratum counts differ from the experimental protocol.",
    )

    query_inputs["query_words"] = (
        query_inputs["query"].str.casefold().str.split().str.len()
    )

    query_inputs["has_numeric"] = (
        query_inputs["query"].str.contains(r"\d", na=False)
    )

    return query_inputs


def assign_folds(queries):
    splitter = StratifiedGroupKFold(
        n_splits=len(FOLD_TO_SPLIT), shuffle=True, random_state=RANDOM_STATE
    )
    folds = np.full(len(queries), -1)
    for fold, (_, held_out) in enumerate(
        splitter.split(queries, queries["stratum"], groups=queries["query_group_id"])
    ):
        require((folds[held_out] == -1).all(), "Held-out folds overlap.")
        folds[held_out] = fold
    require(set(folds) == set(range(len(FOLD_TO_SPLIT))), "Missing queries or empty folds.")
    return folds


def validate_splits(queries, judgments, fingerprints):
    require(
        len(queries) == 480 and queries.index.is_unique and queries["split"].notna().all(),
        "Expected one split assignment for each of the 480 queries.",
    )
    group_folds = queries.groupby("query_group_id")["fold"].nunique()
    require(len(group_folds) == 476 and group_folds.eq(1).all(), "Query group crosses folds.")
    require(
        366 in queries.index and queries.loc[366, ["Exact", "Partial"]].sum() == 0,
        "Expected query 366 to be retained with no positive judgments.",
    )
    require(np.array_equal(queries["fold"], assign_folds(queries)), "Folds are not reproducible.")

    assigned = judgments.assign(split=judgments["query_id"].map(queries["split"]))
    require(assigned["split"].notna().all(), "A cleaned judgment has no split.")
    require(
        assigned[judgments.columns].equals(judgments)
        and assigned.groupby("split").size().to_dict()
        == queries.groupby("split")["total_judgments"].sum().to_dict(),
        "Split assignment changed the cleaned judgments.",
    )
    require(
        all(fingerprint(ROOT / path) == digest for path, digest in fingerprints.items()),
        "WANDS inputs, including the shared catalog, changed during split creation.",
    )


def summarize_splits(queries):
    class_count = queries["query_class"].nunique()
    word_lengths = sorted(queries["query_words"].unique())
    rows = []
    for split in dict.fromkeys(FOLD_TO_SPLIT):
        subset = queries.loc[queries["split"].eq(split)]
        has_exact, has_partial, has_irrelevant = (subset[label].gt(0) for label in RELEVANCE_LABELS)
        has_positive = has_exact | has_partial
        row = {
            "split": split,
            "queries": len(subset),
            "query_share": len(subset) / len(queries),
            "query_groups": subset["query_group_id"].nunique(),
            "judgments": subset["total_judgments"].sum(),
            "exact_judgments": subset["Exact"].sum(),
            "partial_judgments": subset["Partial"].sum(),
            "irrelevant_judgments": subset["Irrelevant"].sum(),
            "queries_with_exact": has_exact.sum(),
            "queries_with_partial": has_partial.sum(),
            "queries_with_irrelevant": has_irrelevant.sum(),
            "queries_with_exact_and_irrelevant": (has_exact & has_irrelevant).sum(),
            "queries_with_positive_and_irrelevant": (has_positive & has_irrelevant).sum(),
            "queries_without_positive": (~has_positive).sum(),
        }
        for stratum, column in enumerate(STRATUM_COLUMNS):
            present = subset["stratum"].eq(stratum)
            row[column] = present.sum()
            row[f"{column}_share"] = present.mean()
        for length in word_lengths:
            present = subset["query_words"].eq(length)
            row[f"queries_with_{length}_words"] = present.sum()
            row[f"share_with_{length}_words"] = present.mean()
        for column in ("query_words", "total_judgments"):
            quantiles = subset[column].quantile([0, 0.25, 0.5, 0.75, 1])
            for stat, value in zip(("min", "q1", "median", "q3", "max"), quantiles, strict=True):
                row[f"{column}_{stat}"] = value
        missing_class = subset["query_class"].isna()
        distinct_classes = subset["query_class"].nunique()
        row.update(
            queries_with_numeric=subset["has_numeric"].sum(),
            numeric_query_share=subset["has_numeric"].mean(),
            distinct_query_classes=distinct_classes,
            query_class_coverage=distinct_classes / class_count,
            queries_missing_class=missing_class.sum(),
            missing_query_class_share=missing_class.mean(),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def save_artifacts(queries, summary, fingerprints, output_dir):
    config = {
        "algorithm": "sklearn.model_selection.StratifiedGroupKFold",
        "target_proportions": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "n_splits": len(FOLD_TO_SPLIT),
        "shuffle": True,
        "random_state": RANDOM_STATE,
        "fold_to_split": dict(enumerate(FOLD_TO_SPLIT)),
        "exact_count_minimums": dict(zip(EXACT_STRATA, EXACT_MINIMUMS, strict=True)),
        "composite_stratification": "2 * zero-based exact-count bin + int(has Irrelevant)",
        "input_order": "ascending query_id",
        "group_column": "query_group_id",
        "reviewed_equivalent_query_pairs": EQUIVALENT_QUERY_PAIRS,
        "input_sha256": fingerprints,
        "scikit_learn_version": sklearn.__version__,
    }
    assignments_path = output_dir / "query_splits.csv"
    summary_path = output_dir / "split_summary.csv"
    config_path = output_dir / "split_config.json"
    for path in (assignments_path, summary_path, config_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Split artifact already exists: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    queries[["query_group_id", "split"]].to_csv(assignments_path, mode="x")
    summary.to_csv(summary_path, index=False, mode="x")
    with config_path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(config, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate the fixed WANDS split artifacts.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    queries, judgments, fingerprints = load_prepared_data()
    queries = build_query_inputs(queries, judgments)
    queries["fold"] = assign_folds(queries)
    queries["split"] = np.asarray(FOLD_TO_SPLIT)[queries["fold"]]
    validate_splits(queries, judgments, fingerprints)
    summary = summarize_splits(queries)
    save_artifacts(queries, summary, fingerprints, args.output_dir)
    print("All integrity checks passed.")
    print(summary[["split", "queries", "query_groups", "judgments"]].to_string(index=False))
    print(f"Query 366 ({queries.at[366, 'query']}) is in {queries.at[366, 'split']}.")
    print(f"Artifacts written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
