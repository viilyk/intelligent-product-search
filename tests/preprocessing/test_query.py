import numpy as np
import pandas as pd
import pytest

from intelligent_product_search.preprocessing.query import build_query_text


@pytest.mark.parametrize("query", [
    {"query": "  Oak Chair!\t"},
    {"query": "  Oak Chair!\t", "query_class": ["invalid and unused"]},
])
def test_original_preserves_raw_text_without_requiring_category(query):
    assert build_query_text(query) == build_query_text(query, method="original") == query["query"]


def test_category_expansion_trims_category_and_preserves_query_and_repeated_terms():
    record = {"query": "Oak chair!", "query_class": "  Chair! DINING  "}
    original = record.copy()
    assert build_query_text(record, method="category_expansion") == "Oak chair! Chair! DINING"
    assert record == original


@pytest.mark.parametrize("category", [None, np.nan, pd.NA, "", " \t\n "])
def test_missing_or_blank_category_falls_back_to_original_text(category):
    text = "  Oak Chair! "
    assert build_query_text(
        {"query": text, "query_class": category}, method="category_expansion"
    ) == text


def test_unsupported_query_representation_method():
    with pytest.raises(ValueError, match="Unsupported query representation method"):
        build_query_text({"query": "Oak"}, method="Q1")


@pytest.mark.parametrize("value", [None, np.nan, pd.NA, "", " \t ", 42])
def test_invalid_query_values(value):
    with pytest.raises(ValueError, match="Expected a non-empty query string"):
        build_query_text({"query": value})


@pytest.mark.parametrize("category", [2, False, ["Chair"], {"class": "Chair"}])
def test_invalid_category_types(category):
    with pytest.raises(TypeError, match="Expected a string or a missing query class"):
        build_query_text({"query": "Oak", "query_class": category}, method="category_expansion")


def test_category_expansion_requires_query_class_field():
    with pytest.raises(KeyError, match="query_class"):
        build_query_text({"query": "Oak"}, method="category_expansion")
