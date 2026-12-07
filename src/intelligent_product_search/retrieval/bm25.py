import math
from collections.abc import Callable, Iterable

import numpy as np

from .inverted_index import InvertedIndex
from .top_k import select_top_k


class BM25:
    def __init__(
        self,
        index: InvertedIndex,
        tokenizer: Callable[[str], list[str]],
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:

        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be finite and positive.")

        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1.")

        self.index = index
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b

        self._idf = self._compute_idf()
        self._length_norm = self._compute_length_norm()

    def _compute_idf(self) -> dict[str, float]:
        n_docs = self.index.n_docs

        return {
            term: math.log1p(
                (n_docs - posting.df + 0.5)
                / (posting.df + 0.5)
            )
            for term, posting in self.index.postings.items()
        }

    def _compute_length_norm(self) -> np.ndarray:
        if self.index.avg_doc_length == 0:
            return np.zeros(
                self.index.n_docs,
                dtype=np.float64,
            )

        return (
            1 - self.b
            + self.b
            * self.index.doc_lengths
            / self.index.avg_doc_length
        )

    def score(self, query: str) -> np.ndarray:
        return self.score_terms(dict.fromkeys(self.tokenizer(query)))

    def score_terms(self, query_terms: Iterable[str]) -> np.ndarray:
        """Score distinct, pretokenized query terms in their given order."""
        scores = np.zeros(
            self.index.n_docs,
            dtype=np.float64,
        )

        for term in query_terms:
            posting = self.index.postings.get(term)

            if posting is None:
                continue

            doc_ids = posting.doc_ids
            tf = posting.term_freqs

            length_norm = self._length_norm[doc_ids]

            if self.k1 >= 1:
                tf_weight = (
                    tf * (1 + 1 / self.k1)
                    / (tf / self.k1 + length_norm)
                )
            else:
                tf_weight = (
                    tf * (self.k1 + 1)
                    / (tf + self.k1 * length_norm)
                )

            term_scores = self._idf[term] * tf_weight

            scores[doc_ids] += term_scores

        return scores


    def search(
        self,
        query: str,
        k: int = 50,
    ) -> tuple[np.ndarray, np.ndarray]:

        scores = self.score(query)

        doc_ids = select_top_k(
            scores=scores,
            product_ids=self.index.product_ids,
            k=k,
        )

        return (
            self.index.product_ids[doc_ids],
            scores[doc_ids],
        )
