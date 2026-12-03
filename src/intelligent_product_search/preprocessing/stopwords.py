from collections.abc import Iterable

from .protected_terms import PROTECTED_TERMS


STOPWORDS = frozenset(
    (
        "a an the "
        "i you he she it we they me him her us them "
        "my your his its our their "
        "am is are was were be been being"
    ).split()
) - PROTECTED_TERMS


def remove_stopwords(tokens: Iterable[str]) -> list[str]:
    return [token for token in tokens if token not in STOPWORDS]