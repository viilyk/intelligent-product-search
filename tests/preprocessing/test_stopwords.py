from intelligent_product_search.preprocessing.protected_terms import PROTECTED_TERMS
from intelligent_product_search.preprocessing.stopwords import STOPWORDS, remove_stopwords


def test_removes_only_the_conservative_words_and_preserves_every_protected_term():
    expected = {
        "an", "the", "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
        "them", "my", "your", "his", "its", "our", "their", "is", "are", "was", "were", "be",
        "been", "being",
    }
    assert STOPWORDS == expected
    assert STOPWORDS.isdisjoint(PROTECTED_TERMS)
    assert remove_stopwords(sorted(expected)) == []
    protected = sorted(PROTECTED_TERMS)
    assert remove_stopwords(iter(protected)) == protected


def test_preserves_meaningful_tokens_in_order_with_repetitions():
    tokens = [
        "the", "no", "table", "and", "an", "chair", "or", "with", "for", "of", "on", "to",
        "12", "in", "below", "50%", "e26", "a", "am", "one", "without", "table", "being",
    ]
    assert remove_stopwords(tokens) == [
        "no", "table", "and", "chair", "or", "with", "for", "of", "on", "to",
        "12", "in", "below", "50%", "e26", "a", "am", "one", "without", "table",
    ]


def test_empty_stopword_input():
    assert remove_stopwords(iter(())) == []
