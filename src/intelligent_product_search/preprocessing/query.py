from collections.abc import Mapping

import pandas as pd


SUPPORTED_QUERY_METHODS = frozenset({
    "original",
    "category_expansion",
})


def build_query_text(
    query: Mapping[str, object],
    *,
    method: str = "original",
) -> str:
    if method not in SUPPORTED_QUERY_METHODS:
        raise ValueError(
            f"Unsupported query representation method: {method}"
        )

    text = query["query"]

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a non-empty query string.")

    if method == "original":
        return text

    query_class = query["query_class"]

    if isinstance(query_class, str):
        query_class = query_class.strip()
        return f"{text} {query_class}" if query_class else text

    if pd.api.types.is_scalar(query_class) and pd.isna(query_class):
        return text

    raise TypeError("Expected a string or a missing query class.")