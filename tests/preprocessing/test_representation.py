import numpy as np
import pandas as pd
import pytest

from intelligent_product_search.preprocessing.representation import (
    REPRESENTATION_FIELDS,
    build_product_text,
    parse_features,
    serialize_features,
    serialize_field,
)
from intelligent_product_search.preprocessing.tokenizer import tokenize

NAME = "product_name"
DESCRIPTION = "product_description"
FEATURES = "product_features"
CLASS = "product_class"
HIERARCHY = "category hierarchy"

FEATURE_TEXT = " Color : Blue |invalid|: empty key|blank:  |Color: navy: matte|Color: Blue||"


@pytest.mark.parametrize(
    "rep_id, fields, expected",
    [
        ("F1", (NAME,), "Desk"),
        ("F2", (NAME, DESCRIPTION), "Desk Small"),
        ("F3", (NAME, FEATURES), "Desk Finish Gloss"),
        ("F4", (NAME, CLASS, HIERARCHY), "Desk Writing Office Furniture Desks"),
        ("F5", (NAME, DESCRIPTION, FEATURES), "Desk Small Finish Gloss"),
        (
            "F6", (NAME, DESCRIPTION, FEATURES, CLASS, HIERARCHY),
            "Desk Small Finish Gloss Writing Office Furniture Desks",
        ),
        ("F7", (NAME, DESCRIPTION, CLASS, HIERARCHY), "Desk Small Writing Office Furniture Desks"),
    ],
)
def test_prescribed_representations_preserve_field_order(rep_id, fields, expected):
    product = {
        HIERARCHY: "Furniture / Desks", CLASS: "Writing|Office", FEATURES: "Finish: Gloss",
        DESCRIPTION: "Small", NAME: "Desk",
    }
    assert REPRESENTATION_FIELDS[rep_id] == fields
    assert build_product_text(product, fields=REPRESENTATION_FIELDS[rep_id]) == expected


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_missing_values_contribute_no_text(missing):
    product = dict.fromkeys(REPRESENTATION_FIELDS["F6"], missing)
    assert build_product_text(product, fields=REPRESENTATION_FIELDS["F6"]) == ""
    product[NAME] = "Desk"
    assert build_product_text(product, fields=REPRESENTATION_FIELDS["F6"]) == "Desk"


@pytest.mark.parametrize("text", ["  Oak / DESK: 42″ | café\t", "e\u0301", "", "  "])
def test_f1_preserves_original_product_names_exactly(text):
    assert build_product_text({NAME: text}, fields=REPRESENTATION_FIELDS["F1"]) == text


def test_serialization_only_changes_designated_field_separators():
    text = "  Indoor|Outdoor / Deck/Patio: Chairs  "
    assert serialize_field(DESCRIPTION, text) == text
    assert serialize_field(CLASS, text) == "  Indoor Outdoor / Deck/Patio: Chairs  "
    assert serialize_field(HIERARCHY, text) == "  Indoor|Outdoor Deck/Patio: Chairs  "


def test_parse_features_preserves_order_repeated_keys_and_identical_pairs():
    assert parse_features(FEATURE_TEXT) == [
        ("Color", "Blue"), ("Color", "navy: matte"), ("Color", "Blue"),
    ]
    assert parse_features("") == []


@pytest.mark.parametrize(
    "include_keys, expected",
    [(True, "Color Blue Color navy: matte Color Blue"), (False, "Blue navy: matte Blue")],
)
def test_serialize_features_in_kv_and_v_modes(include_keys, expected):
    assert serialize_features(FEATURE_TEXT, include_keys=include_keys) == expected
    assert build_product_text(
        {NAME: "Desk", FEATURES: FEATURE_TEXT},
        fields=REPRESENTATION_FIELDS["F3"],
        include_feature_keys=include_keys,
    ) == f"Desk {expected}"


def test_serialized_representation_works_with_p0():
    product = {NAME: "Lamp!", FEATURES: "Finish: Blue-Green|Size: 12:30", CLASS: "Desk|Table"}
    text = build_product_text(product, fields=(NAME, FEATURES, CLASS), include_feature_keys=False)
    assert tokenize(text) == ["lamp", "blue-green", "12:30", "desk", "table"]


@pytest.mark.parametrize(
    "product, fields, error, message",
    [
        ({NAME: "Desk"}, (), ValueError, "At least one field"),
        ({NAME: "Desk"}, (NAME, NAME), ValueError, "Duplicate fields"),
        ({NAME: "Desk"}, (NAME, DESCRIPTION), KeyError, DESCRIPTION),
        ({"rating": "5"}, ("rating",), ValueError, "Unsupported field: rating"),
        ({NAME: 123}, (NAME,), TypeError, "Expected a string or a missing value"),
    ],
)
def test_product_representation_rejects_invalid_fields(product, fields, error, message):
    with pytest.raises(error, match=message):
        build_product_text(product, fields=fields)
