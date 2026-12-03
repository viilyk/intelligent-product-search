import pytest

from intelligent_product_search.preprocessing.morphology import stem_token, stem_tokens
from intelligent_product_search.preprocessing.protected_terms import PROTECTED_TERMS


def test_porter_stemming_preserves_order_count_and_repetitions():
    # The original algorithm stems short -ies words differently from NLTK extensions.
    tokens = ["caresses", "ties", "running", "chairs", "ties", "relational"]
    assert stem_tokens(iter(tokens)) == ["caress", "ti", "run", "chair", "ti", "relat"]


def test_protected_terms_are_preserved():
    terms = sorted(PROTECTED_TERMS)
    assert {"only", "three", "lbs", "in", "never"} <= PROTECTED_TERMS
    assert stem_tokens(terms) == terms


@pytest.mark.parametrize(
    "tokens",
    [
        ["123", "3.50", "1/2", "12.5-in", "10×20", "20lbs", "−10", "50%"],
        ["sku123", "e26", "sku-123/ab"],
        ["chairs!", "self-closing", "indoor/outdoor", "can't", "u.s"],
        ["cafés", "jalapeños", "übergrößen"],
        [],
    ],
)
def test_stemming_preserves_ineligible_tokens(tokens):
    assert stem_tokens(tokens) == tokens


def test_stemming_cache_is_bounded_and_eviction_preserves_results():
    stem_token.cache_clear()
    try:
        assert stem_token("chairs") == stem_token("chairs") == "chair"
        assert stem_token.cache_info().hits == 1
        limit = stem_token.cache_info().maxsize
        assert limit == 65_536
        for i in range(limit):
            stem_token(f"sku{i}")
        before = stem_token.cache_info()
        assert before.currsize == limit
        assert stem_token("chairs") == "chair"
        assert stem_token.cache_info().misses == before.misses + 1
    finally:
        stem_token.cache_clear()
