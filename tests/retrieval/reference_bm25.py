import math
from collections import Counter
from collections.abc import Sequence


def reference_scores(
    documents: Sequence[Sequence[str]],
    query_tokens: Sequence[str],
    k1: float = 1.2,
    b: float = 0.75,
) -> list[float]:

    n_docs = len(documents)

    doc_lengths = [len(doc) for doc in documents]
    avgdl = sum(doc_lengths) / n_docs

    if avgdl == 0:
        return [0.0] * n_docs

    term_counts = [
        Counter(doc) for doc in documents
    ]

    query_terms = list(dict.fromkeys(query_tokens))

    scores = []

    for doc_id in range(n_docs):
        score = 0.0

        for term in query_terms:
            tf = term_counts[doc_id].get(term, 0)

            if tf == 0:
                continue

            df = sum(
                term in counts
                for counts in term_counts
            )

            idf = math.log1p(
                (n_docs - df + 0.5)
                / (df + 0.5)
            )

            score += (
                idf * tf * (k1 + 1)
                / (
                    tf + k1 * (
                        1 - b
                        + b * doc_lengths[doc_id] / avgdl
                    )
                )
            )

        scores.append(score)

    return scores


def reference_top_k(
    scores: Sequence[float],
    product_ids: Sequence[int],
    k: int,
) -> list[int]:

    candidates = [
        (product_id, score)
        for product_id, score in zip(
            product_ids, scores, strict=True
        )
        if score > 0
    ]

    candidates.sort(
        key=lambda item: (-item[1], item[0])
    )

    return [
        product_id
        for product_id, _ in candidates[:k]
    ]