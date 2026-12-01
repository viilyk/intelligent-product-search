from pathlib import Path
import pandas as pd
import hashlib

import json


RELEVANCE_LABELS = ("Exact", "Partial", "Irrelevant")

EQUIVALENT_QUERY_PAIRS = (
    (26, 151),
    (81, 137),
    (93, 388),
    (419, 449),
)

EXPECTED_SPLIT_SHA256 = (
    "246ba31e2c2b0d083e6343ad12ff01d757"
    "948dd81df17a1e44384d38a402799e"
)
    

def load_wands(
    data_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the WANDS dataset.

    Args:
        data_dir: The path to the data directory.

    Returns:
        A tuple of three DataFrames: products, queries, labels.
    """
    products = pd.read_csv(data_dir / "product.csv", sep="\t")
    queries = pd.read_csv(data_dir / "query.csv", sep="\t")
    labels = pd.read_csv(data_dir / "label.csv", sep="\t")

    return products, queries, labels



def validate_raw_data(
    products: pd.DataFrame,
    queries: pd.DataFrame,
    labels: pd.DataFrame,
) -> None:
    """Validate the structure and integrity of the raw WANDS data.

    Args:
        products: Product catalog.
        queries: Search queries.
        labels: Query-product relevance judgments.

    Raises:
        ValueError: If a data integrity constraint is violated.
    """
    schemas = (
        ("products", products, "product_id", ("product_name",)),
        ("queries", queries, "query_id", ("query",)),
        ("labels", labels, "id", ("query_id", "product_id", "label")),
    )

    # Validate required columns and primary keys
    for name, df, primary_key, required in schemas:
        missing = {primary_key, *required} - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing required columns in {name}: {sorted(missing)}"
            )

        if df[primary_key].isna().any():
            raise ValueError(f"Missing {primary_key} in {name}.")

        if not df[primary_key].is_unique:
            raise ValueError(f"Duplicate {primary_key} in {name}.")

    # Validate required text fields
    for name, texts in (
        ("product_name", products["product_name"]),
        ("query", queries["query"]),
    ):
        if texts.isna().any():
            raise ValueError(f"Missing values in {name}.")

        if texts.str.strip().eq("").any():
            raise ValueError(f"Empty strings in {name}.")

    # Validate relevance labels
    invalid = ~labels["label"].isin(RELEVANCE_LABELS)

    if invalid.any():
        raise ValueError(
            f"Invalid relevance labels: "
            f"{labels.loc[invalid, 'label'].unique()}"
        )

    # Validate referential integrity
    if not labels["query_id"].isin(queries["query_id"]).all():
        raise ValueError("Missing or unknown query_id in labels.")

    if not labels["product_id"].isin(products["product_id"]).all():
        raise ValueError("Missing or unknown product_id in labels.")


def clean_relevance_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """Remove redundant judgments and conflicting query-product pairs.

    Args:
        labels: Raw query-product relevance judgments.

    Returns:
        Cleaned relevance judgments with unique query-product pairs.
    """
    pair_columns = ["query_id", "product_id"]

    labels_unique = labels.drop_duplicates(
        subset=[*pair_columns, "label"]
    )

    conflicting = labels_unique.duplicated(
        subset=pair_columns,
        keep=False,
    )

    return labels_unique.loc[~conflicting].copy()


def build_query_groups(queries: pd.DataFrame) -> pd.DataFrame:
    """Assign group IDs using the reviewed equivalent query pairs.

    Args:
        queries: Search queries.

    Returns:
        DataFrame containing query_id and query_group_id.

    Raises:
        ValueError: If a reviewed query group member is missing.
    """
    query_ids = queries["query_id"]

    group_members = {
        query_id
        for pair in EQUIVALENT_QUERY_PAIRS
        for query_id in pair
    }

    missing = group_members - set(query_ids)

    if missing:
        raise ValueError(
            f"Missing reviewed query group members: {sorted(missing)}"
        )

    group_ids = {
        max(pair): min(pair)
        for pair in EQUIVALENT_QUERY_PAIRS
    }

    return queries[["query_id"]].assign(
        query_group_id=query_ids.replace(group_ids)
    )


def fingerprint(path: Path) -> str:
    """Compute the SHA-256 fingerprint of a file."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate_dataset_version(
    products: pd.DataFrame,
    queries: pd.DataFrame,
    raw_labels: pd.DataFrame,
    clean_labels: pd.DataFrame,
) -> None:
    """Validate the expected sizes of the experimental WANDS dataset."""
    expected_sizes = (
        ("products", len(products), 42_994),
        ("queries", len(queries), 480),
        ("raw judgments", len(raw_labels), 233_448),
        ("cleaned judgments", len(clean_labels), 231_859),
    )

    for name, actual, expected in expected_sizes:
        if actual != expected:
            raise ValueError(
                f"Expected {expected:,} {name}, but got {actual:,}."
            )

    if clean_labels.duplicated(["query_id", "product_id"]).any():
        raise ValueError("Duplicate query-product pairs in cleaned judgments.")


def load_query_splits(splits_dir: Path) -> pd.DataFrame:
    """Load the fixed query split assignments."""
    return pd.read_csv(splits_dir / "query_splits.csv")


def validate_query_splits(
    queries: pd.DataFrame,
    splits: pd.DataFrame,
) -> None:
    """Validate fixed split assignments and query group integrity."""
    required = {"query_id", "query_group_id", "split"}
    missing = required - set(splits.columns)

    if missing:
        raise ValueError(f"Missing split columns: {sorted(missing)}")

    if splits[list(required)].isna().any().any():
        raise ValueError("Missing values in split assignments.")

    if not splits["query_id"].is_unique:
        raise ValueError("Duplicate query IDs in split assignments.")

    if set(splits["query_id"]) != set(queries["query_id"]):
        raise ValueError("Split assignments do not match dataset queries.")

    if set(splits["split"]) != {"train", "validation", "test"}:
        raise ValueError("Unexpected split names.")

    # Validate query group assignments
    expected_groups = (
        build_query_groups(queries)
        .set_index("query_id")["query_group_id"]
    )

    actual_groups = splits.set_index("query_id")["query_group_id"]

    if not actual_groups.eq(
        expected_groups.reindex(actual_groups.index)
    ).all():
        raise ValueError("Query group assignments differ from reviewed groups.")

    # Validate group isolation
    if splits.groupby("query_group_id")["split"].nunique().gt(1).any():
        raise ValueError("A query group crosses multiple splits.")

    
def validate_fingerprints(
    data_dir: Path,
    splits_dir: Path,
) -> None:
    """Verify that the raw files match the fixed split configuration."""
    config = json.loads(
        (splits_dir / "split_config.json").read_text(encoding="utf-8")
    )

    expected = config["input_sha256"]

    for filename in ("product.csv", "query.csv", "label.csv"):
        key = f"data/raw/wands/{filename}"
        actual = fingerprint(data_dir / filename)

        if actual != expected[key]:
            raise ValueError(f"Fingerprint mismatch for {filename}.")

    if fingerprint(splits_dir / "query_splits.csv") != EXPECTED_SPLIT_SHA256:
        raise ValueError("Fixed query split assignments have changed.")


def validate_split_sizes(
    splits: pd.DataFrame,
    labels: pd.DataFrame,
) -> None:
    """Validate the expected query, group and judgment counts."""
    expected = {
        "train": (289, 286, 149_524),
        "validation": (96, 95, 40_426),
        "test": (95, 95, 41_909),
    }

    for split, expected_counts in expected.items():
        subset = splits.loc[splits["split"].eq(split)]

        actual_counts = (
            len(subset),
            subset["query_group_id"].nunique(),
            labels["query_id"].isin(subset["query_id"]).sum(),
        )

        if actual_counts != expected_counts:
            raise ValueError(
                f"Unexpected counts for {split}: "
                f"expected {expected_counts}, got {actual_counts}."
            )
        

def load_dataset(
    data_dir: Path,
    splits_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load, prepare and validate the fixed experimental WANDS dataset.

    Args:
        data_dir: Directory containing the raw WANDS files.
        splits_dir: Directory containing the fixed split artifacts.

    Returns:
        Products, queries with split assignments, and cleaned judgments.
    """
    validate_fingerprints(data_dir, splits_dir)

    products, queries, labels = load_wands(data_dir)

    validate_raw_data(products, queries, labels)

    clean_labels = clean_relevance_labels(labels)

    validate_dataset_version(
        products, queries, labels, clean_labels
    )

    splits = load_query_splits(splits_dir)

    validate_query_splits(queries, splits)
    validate_split_sizes(splits, clean_labels)

    queries = queries.merge(
        splits,
        on="query_id",
        validate="one_to_one",
    )

    return products, queries, clean_labels