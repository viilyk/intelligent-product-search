from collections.abc import Callable, Mapping
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from ..preprocessing.representation import REPRESENTATION_FIELDS, serialize_field
from .bm25 import BM25
from .inverted_index import InvertedIndex
from .top_k import select_top_k

FIELDS = REPRESENTATION_FIELDS["F6"]
NAME_FIELD = FIELDS[0]


def build_field_index(
    products: pd.DataFrame, field: str, tokenizer: Callable[[str], list[str]]
) -> InvertedIndex:
    """Keep missing values as empty documents in full-catalog statistics."""
    texts = (
        serialize_field(field, value, include_feature_keys=False)
        for value in products[field]
    )
    return InvertedIndex.build(products["product_id"], texts, tokenizer)


def _active_weights(weights: Mapping[str, float]) -> dict[str, float]:
    if set(weights) - set(FIELDS):
        raise ValueError("Unsupported BM25 field.")
    if any(
        isinstance(weight, bool) or not isinstance(weight, Real)
        or not isfinite(weight) or weight < 0
        for weight in weights.values()
    ):
        raise ValueError("Field weights must be finite and nonnegative.")
    if weights.get(NAME_FIELD, 1) != 1:
        raise ValueError("Product name weight must be 1.")
    return {
        field: weight
        for field in FIELDS
        if (weight := weights.get(field, 1 if field == NAME_FIELD else 0)) > 0
    }


class WeightedFieldBM25:
    """Sum independently normalized field scores before selecting candidates."""

    def __init__(
        self,
        indexes: Mapping[str, InvertedIndex],
        tokenizer: Callable[[str], list[str]],
        weights: Mapping[str, float],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        self.weights = _active_weights(weights)
        if self.weights.keys() - indexes.keys():
            raise ValueError("An active field index is missing.")
        self.product_ids = indexes[NAME_FIELD].product_ids
        self.tokenizer = tokenizer
        self.fields = {}
        for field in self.weights:
            index = indexes[field]
            if not np.array_equal(index.product_ids, self.product_ids):
                raise ValueError("Active field indexes must have aligned product IDs.")
            self.fields[field] = BM25(index, tokenizer, k1=k1, b=b)

    @classmethod
    def build(
        cls,
        products: pd.DataFrame,
        tokenizer: Callable[[str], list[str]],
        weights: Mapping[str, float],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> "WeightedFieldBM25":
        """Build only the indexes used by the deployment configuration."""
        indexes = {
            field: build_field_index(products, field, tokenizer)
            for field in _active_weights(weights)
        }
        return cls(indexes, tokenizer, weights, k1=k1, b=b)

    def score(self, query: str) -> np.ndarray:
        terms = dict.fromkeys(self.tokenizer(query))
        scores = self.fields[NAME_FIELD].score_terms(terms)
        for field, scorer in self.fields.items():
            if field == NAME_FIELD:
                continue
            scores += self.weights[field] * scorer.score_terms(terms)
        return scores

    def search(self, query: str, k: int = 50) -> tuple[np.ndarray, np.ndarray]:
        scores = self.score(query)
        rows = select_top_k(scores, self.product_ids, k)
        return self.product_ids[rows], scores[rows]
