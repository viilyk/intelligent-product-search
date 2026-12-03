import unicodedata

from collections.abc import Callable, Mapping

from .compounds import (
    SUPPORTED_COMPOUND_MODES,
    split_compounds,
)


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


def build_tokenizer(
    config: Mapping[str, object],
) -> Callable[[str], list[str]]:

    if not isinstance(config, Mapping):
        raise ValueError("Expected a preprocessing configuration.")

    config_id = config.get("id")

    if not isinstance(config_id, str) or not config_id.strip():
        raise ValueError("Invalid preprocessing ID.")

    supported_keys = {"id", "compound_splitting"}

    unknown_keys = set(config) - supported_keys
    if unknown_keys:
        raise ValueError(
            f"Unsupported preprocessing options: {unknown_keys}"
        )

    compound_config = config.get("compound_splitting", {})

    if not isinstance(compound_config, Mapping):
        raise ValueError("compound_splitting must be a mapping.")

    unknown_keys = set(compound_config) - {"hyphen", "slash"}
    if unknown_keys:
        raise ValueError(
            f"Unsupported compound splitting options: {unknown_keys}"
        )

    hyphen = compound_config.get("hyphen", "preserve")
    slash = compound_config.get("slash", "preserve")

    for name, mode in (("hyphen", hyphen), ("slash", slash)):
        if (
            not isinstance(mode, str)
            or mode not in SUPPORTED_COMPOUND_MODES
        ):
            raise ValueError(f"Unsupported {name} mode: {mode}")

    if hyphen == slash == "preserve":
        return tokenize

    def configured_tokenizer(text: str) -> list[str]:
        tokens = tokenize(text)

        return split_compounds(
            tokens,
            hyphen=hyphen,
            slash=slash,
        )

    return configured_tokenizer