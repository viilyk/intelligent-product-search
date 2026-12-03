import unicodedata

import pytest

from intelligent_product_search.preprocessing.tokenizer import build_tokenizer, tokenize


def test_normalizes_canonically_equivalent_text_and_lowercases():
    expected = ["café", "ångström"]
    text = "CAFÉ ÅNGSTRÖM"

    assert tokenize(text) == tokenize(unicodedata.normalize("NFD", text)) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        pytest.param("  Oak\tTABLE\nOak\u00a0chair ", ["oak", "table", "oak", "chair"],
                     id="whitespace-order-and-repeats"),
        pytest.param("«“Oak”…» ［TABLE！］ —chair—", ["oak", "table", "chair"],
                     id="unicode-boundary-punctuation"),
        pytest.param(
            "SKU-123/AB self-closing 3.50 1/2 10×20 12.5-in O’Neil",
            ["sku-123/ab", "self-closing", "3.50", "1/2", "10×20", "12.5-in", "o’neil"],
            id="identifiers-compounds-numbers-and-internal-punctuation",
        ),
        pytest.param("The chairs were running", ["the", "chairs", "were", "running"],
                     id="no-stop-word-removal-or-stemming"),
        pytest.param("", [], id="empty"),
        pytest.param(" \t\n\u00a0", [], id="whitespace-only"),
        pytest.param("… —— «» \"!\"", [], id="punctuation-only"),
    ],
)
def test_tokenize_p0(text, expected):
    assert tokenize(text) == expected


def test_p0_strips_numeric_boundary_punctuation():
    assert tokenize('50% 12" -10 .5 #1234') == ["50", "12", "10", "5", "1234"]


@pytest.mark.parametrize("config", [
    {"id": "P0"},
    {"id": "P0", "compound_splitting": {"hyphen": "preserve", "slash": "preserve"}},
])
def test_factory_preserve_modes_use_original_p0(config):
    assert build_tokenizer(config) is tokenize


def test_factory_applies_compounds_after_p0_normalization():
    configured = build_tokenizer({
        "id": "P1d", "compound_splitting": {"hyphen": "preserve_and_split", "slash": "split"},
    })
    assert configured("«MID-CENTURY!» POLYESTER/POLYESTER CAFE\u0301-AU-LAIT 1/2 .5 -10") == [
        "mid-century", "mid", "century", "polyester", "café-au-lait", "1/2", "5", "10",
    ]
    assert configured(" … ") == []


def test_configured_tokenizers_are_independent():
    config = {"id": "P1", "compound_splitting": {"hyphen": "split"}}
    hyphen = build_tokenizer(config)
    config["compound_splitting"] = {"slash": "preserve_and_split"}
    slash = build_tokenizer(config)
    text = "oak-table desk/chair"
    assert hyphen(text) == ["oak", "table", "desk/chair"]
    assert slash(text) == ["oak-table", "desk/chair", "desk", "chair"]
    assert hyphen(text) == ["oak", "table", "desk/chair"]


@pytest.mark.parametrize(
    "config, message",
    [
        (None, "Expected a preprocessing configuration"),
        ([], "Expected a preprocessing configuration"),
        ({}, "Invalid preprocessing ID"),
        ({"id": 1}, "Invalid preprocessing ID"),
        ({"id": " \t"}, "Invalid preprocessing ID"),
        ({"id": "P1", "lemmatization": True}, "Unsupported preprocessing options"),
        ({"id": "P1", "compound_splitting": None}, "compound_splitting must be a mapping"),
        ({"id": "P1", "compound_splitting": {"period": "split"}}, "Unsupported compound splitting"),
        ({"id": "P1", "compound_splitting": {"hyphen": "other"}}, "Unsupported hyphen mode"),
        ({"id": "P1", "compound_splitting": {"slash": []}}, "Unsupported slash mode"),
        ({"id": "P1", "compound_splitting": {"slash": 1}}, "Unsupported slash mode"),
    ],
)
def test_factory_rejects_malformed_preprocessing_config(config, message):
    with pytest.raises(ValueError, match=message):
        build_tokenizer(config)


def test_p2_factory_enables_protected_porter_stemming_after_p0():
    p2 = build_tokenizer({"id": "P2", "stemming": {"method": "porter"}})
    assert p2("«Chairs!» CHAIRS only 12.5-in E26 CaféS") == [
        "chair", "chair", "only", "12.5-in", "e26", "cafés",
    ]


def test_factory_splits_before_stemming_components():
    options = {"compound_splitting": {"hyphen": "preserve_and_split", "slash": "split"}}
    p1 = build_tokenizer({"id": "P1", **options})
    combined = build_tokenizer({"id": "combined", **options, "stemming": {"method": "porter"}})
    text = "CHAIRS-TABLES! only/chairs 24-inch"
    assert p1(text) == ["chairs-tables", "chairs", "tables", "only", "chairs", "24-inch"]
    assert combined(text) == ["chairs-tables", "chair", "tabl", "only", "chair", "24-inch"]


@pytest.mark.parametrize(
    "stemming, message",
    [
        (None, "stemming must be a mapping"),
        ("porter", "stemming must be a mapping"),
        ({}, "Invalid stemming configuration"),
        ({"method": "porter", "mode": "nltk"}, "Invalid stemming configuration"),
        ({"method": "snowball"}, "Unsupported stemming method"),
        ({"method": 1}, "Unsupported stemming method"),
        ({"method": ["porter"]}, "Unsupported stemming method"),
    ],
)
def test_factory_rejects_invalid_stemming_config(stemming, message):
    with pytest.raises(ValueError, match=message):
        build_tokenizer({"id": "P2", "stemming": stemming})
