from math import log
from sys import float_info

import numpy as np
import pytest

from intelligent_product_search.preprocessing.tokenizer import tokenize
from intelligent_product_search.retrieval.bm25 import BM25
from intelligent_product_search.retrieval.inverted_index import InvertedIndex

from .reference_bm25 import reference_scores, reference_top_k


def test_manual_scores_follow_internal_document_order():
    index = InvertedIndex.build([90, 12, 45], ["oak oak", "oak pine", ""], tokenize)
    model = BM25(index, tokenize, k1=1.2, b=0.75)
    # N=3, df(oak)=2, df(pine)=1, and both matching documents have length 2
    # against an average of 4/3, giving a shared normalization term of 1.65.
    expected = [
        log(1.6) * 4.4 / 3.65,
        (log(1.6) + log(8 / 3)) * 2.2 / 2.65,
        0,
    ]

    np.testing.assert_allclose(model.score("oak pine"), expected, rtol=1e-12, atol=1e-12)


def test_positive_idf_for_a_term_in_every_document_and_tf_saturation():
    index = InvertedIndex.build([30, 50, 20], ["oak", "oak oak", "oak " * 4], tokenize)
    model = BM25(index, tokenize, k1=1, b=0)
    scores = model.score("oak")
    idf = log(1 + 0.5 / 3.5)

    np.testing.assert_allclose(scores, idf * np.array([1, 4 / 3, 8 / 5]), rtol=1e-12, atol=1e-12)
    assert 0 < scores[0] < scores[1] < scores[2] < 2 * scores[0]
    assert scores[2] - scores[1] < scores[1] - scores[0]


def test_length_normalization_penalizes_longer_documents_at_equal_tf():
    index = InvertedIndex.build([42, 17], ["oak pine pine pine", "oak"], tokenize)

    unnormalized = BM25(index, tokenize, b=0).score("oak")
    normalized = BM25(index, tokenize, b=1).score("oak")

    assert unnormalized[0] == unnormalized[1]
    assert normalized[0] < unnormalized[0] < normalized[1]


def test_query_terms_are_binary_and_unknown_terms_are_ignored():
    index = InvertedIndex.build([90, 1, 40], ["oak pine", "pine oak oak", "cedar"], tokenize)
    model = BM25(index, tokenize)
    expected = model.score("oak pine")

    assert expected[0] > 0 and expected[1] > 0 and expected[2] == 0
    np.testing.assert_array_equal(model.score("OAK oak pine unknown pine"), expected)
    np.testing.assert_array_equal(model.score("oak pine"), expected)


@pytest.mark.parametrize("texts", [["oak", "", "pine"], ["", "…", " \t"]], ids=["mixed", "empty"])
@pytest.mark.parametrize("query", ["", " … ", "unmatched"], ids=["empty", "no-tokens", "unknown"])
def test_empty_or_unmatched_queries_return_no_results(texts, query):
    model = BM25(InvertedIndex.build([80, 5, 40], texts, tokenize), tokenize)

    np.testing.assert_array_equal(model.score(query), [0, 0, 0])
    ids, scores = model.search(query, k=5)
    assert ids.size == scores.size == 0


@pytest.mark.parametrize("k1", [0, -0.5, float("nan"), float("inf"), -float("inf")])
def test_bm25_rejects_invalid_k1(k1):
    index = InvertedIndex.build([10], ["oak"], tokenize)

    with pytest.raises(ValueError, match="k1"):
        BM25(index, tokenize, k1=k1)


@pytest.mark.parametrize("b", [-0.01, 1.01, float("nan"), float("inf"), -float("inf")])
def test_bm25_rejects_invalid_b(b):
    index = InvertedIndex.build([10], ["oak"], tokenize)

    with pytest.raises(ValueError, match="b"):
        BM25(index, tokenize, b=b)


def test_large_finite_k1_preserves_finite_scores():
    index = InvertedIndex.build([10], ["oak " * 10], tokenize)
    model = BM25(index, tokenize, k1=float_info.max, b=0)

    with np.errstate(over="ignore", invalid="ignore"):
        scores = model.score("oak")

    # With one document and b=0, the TF factor approaches 10 as k1 grows.
    np.testing.assert_allclose(scores, [10 * log(4 / 3)], rtol=1e-12, atol=1e-12)


@pytest.fixture(scope="module", params=[7, 170])
def randomized_corpus(request):
    rng = np.random.default_rng(request.param)
    product_ids = rng.choice(np.arange(100, 1000), size=14, replace=False)
    documents = [[], ["rare", "oak", "oak"], ["oak", "oak"]]
    for length in rng.integers(1, 10, size=len(product_ids) - len(documents)):
        documents.append(["oak", *rng.choice(["oak", "pine", "chair", "metal"], size=length)])
    index = InvertedIndex.build(product_ids, map(" ".join, documents), tokenize)
    return product_ids, documents, index


@pytest.mark.parametrize("k1", [0.5, 0.8, 1.2, 1.5, 2.0])
@pytest.mark.parametrize("b", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_protocol_grid_matches_reference_scores_and_ranks_production_scores(
    randomized_corpus, k1, b
):
    product_ids, documents, index = randomized_corpus
    model = BM25(index, tokenize, k1=k1, b=b)
    for query_tokens in (["oak"], ["rare", "oak", "oak", "pine", "unknown"], ["unknown"]):
        query = " ".join(query_tokens)
        actual_scores = model.score(query)
        expected_scores = reference_scores(documents, query_tokens, k1=k1, b=b)

        np.testing.assert_allclose(actual_scores, expected_scores, rtol=1e-12, atol=1e-12)
        assert np.isfinite(actual_scores).all()
        assert (actual_scores >= 0).all()
        assert actual_scores[0] == 0
        expected_scores_by_id = dict(zip(product_ids, actual_scores, strict=True))

        for k in (1, 5, len(documents) + 2):
            expected_ids = reference_top_k(actual_scores, product_ids, k)
            found_ids, found_scores = model.search(query, k)
            np.testing.assert_array_equal(found_ids, expected_ids)
            np.testing.assert_array_equal(
                found_scores, [expected_scores_by_id[product_id] for product_id in expected_ids]
            )
            assert len(found_ids) == len(set(found_ids)) <= k
            assert (found_scores > 0).all()


def test_index_reuse_preserves_postings_lengths_and_first_model_scores():
    index = InvertedIndex.build([11, 42, 7], ["pine", "oak oak pine", ""], tokenize)
    lengths = index.doc_lengths.copy()
    product_ids = index.product_ids.copy()
    postings = {
        term: (posting.doc_ids.copy(), posting.term_freqs.copy())
        for term, posting in index.postings.items()
    }
    average = index.avg_doc_length

    first = BM25(index, tokenize, k1=0.5, b=0)
    first_scores = first.score("oak pine")
    baseline = first_scores.copy()
    second = BM25(index, tokenize, k1=2, b=1)
    assert not np.array_equal(second.score("oak pine"), baseline)
    second.search("oak pine", k=1)

    np.testing.assert_array_equal(first.score("oak pine"), baseline)
    np.testing.assert_array_equal(first_scores, baseline)
    np.testing.assert_array_equal(index.doc_lengths, lengths)
    np.testing.assert_array_equal(index.product_ids, product_ids)
    assert index.avg_doc_length == average
    assert set(index.postings) == set(postings)
    for term, (doc_ids, frequencies) in postings.items():
        np.testing.assert_array_equal(index.postings[term].doc_ids, doc_ids)
        np.testing.assert_array_equal(index.postings[term].term_freqs, frequencies)


@pytest.mark.parametrize("k,expected_ids", [(2, [11, 30]), (8, [11, 30, 80])])
def test_search_matches_complete_reference_output_on_controlled_ties(k, expected_ids):
    product_ids = [80, 2, 11, 30, 5]
    documents = [["oak"], ["steel"], ["oak", "oak"], ["oak"], []]
    index = InvertedIndex.build(product_ids, map(" ".join, documents), tokenize)
    model = BM25(index, tokenize, k1=1.2, b=0)
    scores = reference_scores(documents, ["oak"], k1=1.2, b=0)
    expected_by_id = dict(zip(product_ids, scores, strict=True))

    ranked_ids, ranked_scores = model.search("oak", k)
    again_ids, again_scores = model.search("oak", k)

    assert reference_top_k(scores, product_ids, k) == expected_ids
    np.testing.assert_array_equal(ranked_ids, expected_ids)
    np.testing.assert_allclose(
        ranked_scores, [expected_by_id[product_id] for product_id in expected_ids],
        rtol=1e-12, atol=1e-12,
    )
    np.testing.assert_array_equal(again_ids, ranked_ids)
    np.testing.assert_array_equal(again_scores, ranked_scores)
