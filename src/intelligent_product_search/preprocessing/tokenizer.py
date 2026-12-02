import unicodedata


def _strip_boundary_punctuation(token: str) -> str:
    start = 0
    end = len(token)

    while start < end and unicodedata.category(
        token[start]
    ).startswith("P"):
        start += 1

    while end > start and unicodedata.category(
        token[end - 1]
    ).startswith("P"):
        end -= 1

    return token[start:end]


def tokenize(text: str) -> list[str]:
    """Apply baseline P0 tokenization."""

    text = unicodedata.normalize("NFC", text).lower()

    tokens = []

    for token in text.split():
        token = _strip_boundary_punctuation(token)

        if token:
            tokens.append(token)

    return tokens