from dataclasses import dataclass
from collections.abc import Callable, Iterable, Sequence
from collections import Counter, defaultdict

import numpy as np



@dataclass(frozen=True, slots=True)
class PostingList:
    doc_ids: np.ndarray
    term_freqs: np.ndarray

    @property
    def df(self) -> int:
        return len(self.doc_ids)


@dataclass(frozen=True, slots=True)
class InvertedIndex:
    postings: dict[str, PostingList]
    product_ids: np.ndarray
    doc_lengths: np.ndarray
    avg_doc_length: float

    @property
    def n_docs(self) -> int:
        return len(self.product_ids)

    @property
    def vocabulary_size(self) -> int:
        return len(self.postings)

    @classmethod
    def build(
        cls,
        product_ids: Sequence[int],
        texts: Iterable[str],
        tokenizer: Callable[[str], list[str]],
    ) -> "InvertedIndex":

        product_ids = np.array(product_ids, dtype=np.int64)
        n_docs = len(product_ids)

        if n_docs == 0:
            raise ValueError("Catalog must not be empty.")

        if len(set(product_ids)) != n_docs:
            raise ValueError("Duplicate product IDs.")

        doc_lengths = np.zeros(n_docs, dtype=np.int32)

        temporary_postings = defaultdict(
            lambda: ([], [])
        )

        for doc_id, (_, text) in enumerate(
            zip(product_ids, texts, strict=True)
        ):
            tokens = tokenizer(text)

            doc_lengths[doc_id] = len(tokens)

            for term, tf in Counter(tokens).items():
                doc_ids, term_freqs = temporary_postings[term]

                doc_ids.append(doc_id)
                term_freqs.append(tf)

        postings = {}

        for term, (doc_ids, term_freqs) in (
            temporary_postings.items()
        ):
            postings[term] = PostingList(
                doc_ids=np.array(doc_ids, dtype=np.int32),
                term_freqs=np.array(
                    term_freqs, dtype=np.int32
                ),
            )

        return cls(
            postings=postings,
            product_ids=product_ids,
            doc_lengths=doc_lengths,
            avg_doc_length=float(doc_lengths.mean()),
        )