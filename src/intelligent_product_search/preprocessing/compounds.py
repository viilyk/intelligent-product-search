import re
from collections.abc import Iterable


HYPHEN_PATTERN = re.compile(r"[a-z]+(?:-[a-z]+)+")
SLASH_PATTERN = re.compile(r"[a-z]+(?:/[a-z]+)+")

SUPPORTED_COMPOUND_MODES = frozenset({
    "preserve",
    "split",
    "preserve_and_split",
})


def split_compounds(
    tokens: Iterable[str],
    *,
    hyphen: str = "preserve",
    slash: str = "preserve",
) -> list[str]:
    if hyphen not in SUPPORTED_COMPOUND_MODES:
        raise ValueError(f"Unsupported hyphen mode: {hyphen}")

    if slash not in SUPPORTED_COMPOUND_MODES:
        raise ValueError(f"Unsupported slash mode: {slash}")

    result = []

    for token in tokens:
        if HYPHEN_PATTERN.fullmatch(token):
            mode = hyphen
            separator = "-"
        elif SLASH_PATTERN.fullmatch(token):
            mode = slash
            separator = "/"
        else:
            result.append(token)
            continue

        if mode == "preserve":
            result.append(token)
            continue

        if mode == "preserve_and_split":
            result.append(token)

        parts = token.split(separator)
        result.extend(dict.fromkeys(parts))

    return result