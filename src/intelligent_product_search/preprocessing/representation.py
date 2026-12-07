from collections.abc import Mapping, Sequence

import pandas as pd


REPRESENTATION_FIELDS = {
    "F1": ("product_name",),
    "F2": (
        "product_name",
        "product_description",
    ),
    "F3": (
        "product_name",
        "product_features",
    ),
    "F4": (
        "product_name",
        "product_class",
        "category hierarchy",
    ),
    "F5": (
        "product_name",
        "product_description",
        "product_features",
    ),
    "F5-C": (
        "product_name",
        "product_description",
        "product_features",
        "product_class",
    ),
    "F5-H": (
        "product_name",
        "product_description",
        "product_features",
        "category hierarchy",
    ),
    "F6": (
        "product_name",
        "product_description",
        "product_features",
        "product_class",
        "category hierarchy",
    ),
    "F7": (
        "product_name",
        "product_description",
        "product_class",
        "category hierarchy",
    ),
}

SUPPORTED_FIELDS = frozenset(REPRESENTATION_FIELDS["F6"])

def _normalize_missing(value: object) -> str:
    """Convert missing textual values to empty strings."""
    if isinstance(value, str):
        return value

    if pd.api.types.is_scalar(value) and pd.isna(value):
        return ""

    raise TypeError("Expected a string or a missing value.")


def parse_features(text: str) -> list[tuple[str, str]]:
    """Extract valid attribute pairs in their original order."""
    pairs = []

    for entry in text.split("|"):
        key, separator, value = entry.partition(":")

        key = key.strip()
        value = value.strip()

        if separator and key and value:
            pairs.append((key, value))

    return pairs


def serialize_features(
    text: str,
    *,
    include_keys: bool = True,
) -> str:
    """Serialize valid product attributes."""
    pairs = parse_features(text)

    if include_keys:
        return " ".join(
            f"{key} {value}"
            for key, value in pairs
        )

    return " ".join(value for _, value in pairs)


def serialize_field(
    field: str,
    value: object,
    *,
    include_feature_keys: bool = True,
) -> str:
    """Convert a product field into textual representation."""
    if field not in SUPPORTED_FIELDS:
        raise ValueError(f"Unsupported field: {field}")

    text = _normalize_missing(value)

    if field == "product_features":
        return serialize_features(
            text,
            include_keys=include_feature_keys,
        )

    if field == "product_class":
        return text.replace("|", " ")

    if field == "category hierarchy":
        return text.replace(" / ", " ")

    return text


def build_product_text(
    product: Mapping[str, object],
    *,
    fields: Sequence[str],
    include_feature_keys: bool = True,
) -> str:
    """Concatenate selected serialized product fields."""
    if not fields:
        raise ValueError("At least one field is required.")

    if len(fields) != len(set(fields)):
        raise ValueError("Duplicate fields are not allowed.")

    parts = []

    for field in fields:
        text = serialize_field(
            field,
            product[field],
            include_feature_keys=include_feature_keys,
        )

        if text:
            parts.append(text)

    return " ".join(parts)
