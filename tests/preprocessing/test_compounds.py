import pytest

from intelligent_product_search.preprocessing.compounds import split_compounds


@pytest.mark.parametrize(
    "hyphen, slash, expected",
    [
        ("preserve", "preserve", ["ready-to-use", "black/blue/white"]),
        ("split", "preserve", ["ready", "to", "use", "black/blue/white"]),
        (
            "preserve_and_split", "preserve",
            ["ready-to-use", "ready", "to", "use", "black/blue/white"],
        ),
        ("preserve", "split", ["ready-to-use", "black", "blue", "white"]),
        (
            "preserve", "preserve_and_split",
            ["ready-to-use", "black/blue/white", "black", "blue", "white"],
        ),
        (
            "split", "preserve_and_split",
            ["ready", "to", "use", "black/blue/white", "black", "blue", "white"],
        ),
    ],
)
def test_compound_modes_are_independent(hyphen, slash, expected):
    tokens = ["ready-to-use", "black/blue/white"]
    assert split_compounds(tokens, hyphen=hyphen, slash=slash) == expected


def test_compounds_deduplicate_components_in_order_and_preserve_cross_token_frequency():
    tokens = ["blue-oak-blue", "polyester/polyester", "blue-oak-blue", "polyester", "blue"]
    expected = [
        "blue-oak-blue", "blue", "oak", "polyester", "blue-oak-blue", "blue", "oak", "polyester", "blue",
    ]
    settings = {"hyphen": "preserve_and_split", "slash": "split"}
    assert split_compounds(iter(tokens), **settings) == expected
    assert split_compounds(tokens, **settings) == expected


def test_nonmatching_tokens_are_preserved():
    tokens = [
        "1/2", "18/10", "50-100", "3.5-inch", "e26/medium", "sku-123/ab", "z97.1",
        "u.s", "lbs./cu", "blue/green-red", "post--war", "red//blue", "blue-green!",
        "café-au-lait", "indoor–outdoor", "polyester∕polyester", "OAK-TABLE", "plain",
    ]
    assert split_compounds(tokens, hyphen="split", slash="split") == tokens


def test_empty_compound_input():
    assert split_compounds(iter(()), hyphen="split", slash="preserve_and_split") == []


@pytest.mark.parametrize("separator", ["hyphen", "slash"])
def test_split_compounds_rejects_unsupported_string_modes(separator):
    with pytest.raises(ValueError, match=f"Unsupported {separator} mode"):
        split_compounds([], **{separator: "unknown"})
