import unicodedata

import pytest

from intelligent_product_search.preprocessing.tokenizer import tokenize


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
