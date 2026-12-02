import pandas as pd


RELEVANCE_GRADES = {
    "Exact": 2,
    "Partial": 1,
    "Irrelevant": 0,
}

QueryQrels = dict[int, int]
Qrels = dict[int, QueryQrels]


def build_qrels(labels: pd.DataFrame) -> Qrels:
    if labels.duplicated(
        ["query_id", "product_id"]
    ).any():
        raise ValueError(
            "Qrels require unique query-product pairs."
        )

    invalid_mask = ~labels["label"].isin(RELEVANCE_GRADES)

    if invalid_mask.any():
        invalid_labels = labels.loc[
            invalid_mask, "label"
        ].unique().tolist()

        raise ValueError(
            f"Unknown relevance labels: {invalid_labels}."
        )

    qrels: Qrels = {}

    for query_id, product_id, label in labels[
        ["query_id", "product_id", "label"]
    ].itertuples(index=False, name=None):
        query_qrels = qrels.setdefault(query_id, {})
        query_qrels[product_id] = RELEVANCE_GRADES[label]

    return qrels


def get_relevant_ids(
    query_qrels: QueryQrels,
    min_grade: int,
) -> set[int]:
    """Return product IDs satisfying a relevance threshold."""
    return {
        product_id
        for product_id, grade in query_qrels.items()
        if grade >= min_grade
    }


def get_grade(
    query_qrels: QueryQrels,
    product_id: int,
) -> int | None:
    """Return the known grade, or None for an unjudged product."""
    return query_qrels.get(product_id)


def relevance_gain(grade: int) -> int:
    """Compute exponential relevance gain."""
    return 2 ** grade - 1

from collections.abc import Sequence


def get_evaluation_grades(
    product_ids: Sequence[int],
    query_qrels: QueryQrels,
) -> list[int]:
    """Return grades for evaluation.

    Unjudged products receive zero credit without modifying
    the original relevance judgments. Product order is preserved.
    """
    return [
        query_qrels.get(product_id, 0)
        for product_id in product_ids
    ]
