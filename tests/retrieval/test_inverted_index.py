from collections import Counter

import numpy as np
import pytest

from intelligent_product_search.preprocessing.tokenizer import tokenize
from intelligent_product_search.retrieval.inverted_index import InvertedIndex


def test_index_stores_exact_postings_and_catalog_alignment():
    index = InvertedIndex.build(
        [90, 8, 41, 12], ["Oak oak chair", "…", "Oak TABLE", "Oak oak chair"], tokenize
    )

    assert index.n_docs == 4
    assert index.vocabulary_size == 3
    assert index.avg_doc_length == 2
    np.testing.assert_array_equal(index.product_ids, [90, 8, 41, 12])
    np.testing.assert_array_equal(index.doc_lengths, [3, 0, 2, 3])
    assert index.product_ids.dtype == np.int64
    assert index.doc_lengths.dtype == np.int32

    expected = {
        "oak": ([0, 2, 3], [2, 1, 2]),
        "chair": ([0, 3], [1, 1]),
        "table": ([2], [1]),
    }
    assert set(index.postings) == set(expected)
    for term, (doc_ids, frequencies) in expected.items():
        posting = index.postings[term]
        assert posting.df == len(doc_ids)
        assert posting.doc_ids.dtype == posting.term_freqs.dtype == np.int32
        np.testing.assert_array_equal(posting.doc_ids, doc_ids)
        np.testing.assert_array_equal(posting.term_freqs, frequencies)


def test_all_empty_documents_still_belong_to_catalog():
    index = InvertedIndex.build([20, 10, 30], ["", " \t", "…"], tokenize)

    assert index.n_docs == 3
    assert index.vocabulary_size == 0
    assert index.postings == {}
    assert index.avg_doc_length == 0
    np.testing.assert_array_equal(index.doc_lengths, [0, 0, 0])
    np.testing.assert_array_equal(index.product_ids, [20, 10, 30])


def test_index_accepts_text_generator_and_custom_tokenizer():
    texts = (text for text in ["A|red chair|A", "B|A"])
    index = InvertedIndex.build([10, 5], texts, lambda text: text.split("|"))

    assert set(index.postings) == {"A", "B", "red chair"}
    np.testing.assert_array_equal(index.doc_lengths, [3, 2])
    np.testing.assert_array_equal(index.postings["A"].doc_ids, [0, 1])
    np.testing.assert_array_equal(index.postings["A"].term_freqs, [2, 1])


@pytest.mark.parametrize(
    "ids,texts,message",
    [
        pytest.param([], [], "empty", id="empty-catalog"),
        pytest.param([10, 10], ["oak", "pine"], "Duplicate", id="duplicate-id"),
        pytest.param([10, 20], ["oak"], None, id="too-few-texts"),
        pytest.param([10], ["oak", "pine"], None, id="too-many-texts"),
    ],
)
def test_index_rejects_invalid_catalog(ids, texts, message):
    with pytest.raises(ValueError, match=message):
        InvertedIndex.build(ids, iter(texts), tokenize)


@pytest.mark.parametrize("seed", [16, 205, 819])
def test_randomized_postings_match_independent_document_counts(seed):
    rng = np.random.default_rng(seed)
    vocabulary = ["oak", "pine", "chair", "blue", "table", "metal"]
    ids = rng.choice(np.arange(100, 1000), size=20, replace=False)
    documents = [rng.choice(vocabulary, size=length).tolist()
                 for length in rng.integers(0, 14, size=len(ids))]
    counts = [Counter(document) for document in documents]
    expected_terms = set().union(*counts)
    expected_lengths = [len(document) for document in documents]

    index = InvertedIndex.build(ids, (" ".join(doc) for doc in documents), str.split)

    assert index.n_docs == len(ids)
    assert index.vocabulary_size == len(expected_terms)
    assert set(index.postings) == expected_terms
    assert index.avg_doc_length == pytest.approx(sum(expected_lengths) / len(ids))
    np.testing.assert_array_equal(index.product_ids, ids)
    np.testing.assert_array_equal(index.doc_lengths, expected_lengths)
    totals = np.zeros(len(ids), dtype=np.int64)
    for term, posting in index.postings.items():
        matching = [(doc_id, count[term]) for doc_id, count in enumerate(counts) if term in count]
        doc_ids, frequencies = zip(*matching)
        assert posting.df == len(matching)
        np.testing.assert_array_equal(posting.doc_ids, doc_ids)
        np.testing.assert_array_equal(posting.term_freqs, frequencies)
        assert (np.diff(posting.doc_ids) > 0).all()
        assert (posting.term_freqs > 0).all()
        np.add.at(totals, posting.doc_ids, posting.term_freqs)

    np.testing.assert_array_equal(totals, index.doc_lengths)
