from math import log1p

import numpy as np
import pandas as pd
import pytest

from intelligent_product_search.preprocessing.tokenizer import tokenize
from intelligent_product_search.retrieval.bm25 import BM25
from intelligent_product_search.retrieval.inverted_index import InvertedIndex
from intelligent_product_search.retrieval.weighted_field_bm25 import (
    WeightedFieldBM25,
    build_field_index,
)


def test_weighted_scores_use_independent_statistics_including_missing_fields():
    products = pd.DataFrame({
        "product_id": [20, 10, 30],
        "product_name": ["wood wood", "oak", "oak"],
        "product_features": [None, "material: wood", "material: wood | color: red"],
    })
    model = WeightedFieldBM25.build(products, tokenize, {"product_features": 0.5})
    name_idf = log1p(2.5 / 1.5)
    feature_idf = log1p(1.5 / 2.5)
    expected = [
        name_idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 2 / (4 / 3))),
        0.5 * feature_idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 1)),
        0.5 * feature_idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2)),
    ]
    np.testing.assert_allclose(model.score("wood wood"), expected)
    np.testing.assert_array_equal(model.search("material")[0], [])


def test_name_only_matches_bm25_and_ignores_zero_weight_fields():
    products = pd.DataFrame({"product_id": [4, 2, 1], "product_name": ["oak", "oak", None]})
    name_index = build_field_index(products, "product_name", tokenize)
    model = WeightedFieldBM25.build(products, tokenize, {"category hierarchy": 0})
    assert list(model.fields) == ["product_name"]
    standard = BM25(name_index, tokenize)
    np.testing.assert_array_equal(model.score("oak"), standard.score("oak"))
    np.testing.assert_array_equal(model.search("oak", 1)[0], [2])


def test_full_catalog_sum_precedes_top_k():
    products = pd.DataFrame({
        "product_id": [300, 200, 100],
        "product_name": ["oak oak", "", "oak"],
        "product_description": ["", "oak oak", "oak"],
    })
    model = WeightedFieldBM25.build(products, tokenize, {"product_description": 1}, b=0)
    assert model.fields["product_name"].search("oak", 1)[0].tolist() == [300]
    assert model.fields["product_description"].search("oak", 1)[0].tolist() == [200]
    assert model.search("oak", 1)[0].tolist() == [100]


def test_empty_indexes_return_no_candidates():
    products = pd.DataFrame({"product_id": [4, 2], "product_name": [None, ""],
                             "product_description": ["", None]})
    model = WeightedFieldBM25.build(products, tokenize, {"product_description": 1}, b=1)
    np.testing.assert_array_equal(model.score("oak"), [0, 0])
    assert model.search("oak")[0].size == 0


def test_rejects_reordered_active_indexes():
    name = InvertedIndex.build([2, 1], ["oak", "pine"], tokenize)
    description = InvertedIndex.build([1, 2], ["pine", "oak"], tokenize)
    indexes = {"product_name": name, "product_description": description}
    with pytest.raises(ValueError, match="aligned"):
        WeightedFieldBM25(indexes, tokenize, {"product_description": 1})


@pytest.mark.parametrize("weights", [
    {"product_name": 0}, {"product_description": -1},
    {"product_description": np.nan}, {"product_description": np.inf}, {"query_class": 1},
])
def test_rejects_invalid_weights(weights):
    products = pd.DataFrame({"product_id": [1], "product_name": ["oak"]})
    with pytest.raises(ValueError):
        WeightedFieldBM25.build(products, tokenize, weights)
