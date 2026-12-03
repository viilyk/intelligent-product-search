from collections.abc import Iterable
from functools import lru_cache

from nltk.stem import PorterStemmer

from .protected_terms import PROTECTED_TERMS


_STEMMER = PorterStemmer(
    mode=PorterStemmer.ORIGINAL_ALGORITHM
)


@lru_cache(maxsize=65_536)
def stem_token(token: str) -> str:
    if (
        token.isascii()
        and token.isalpha()
        and token not in PROTECTED_TERMS
    ):
        return _STEMMER.stem(token)

    return token


def stem_tokens(tokens: Iterable[str]) -> list[str]:
    return [stem_token(token) for token in tokens]