import pandas as pd
import pytest

from intelligent_product_search.evaluation.relevance import (
    build_qrels,
    get_evaluation_grades,
    get_grade,
    get_relevant_ids,
    relevance_gain,
)


def test_build_qrels_maps_labels_and_keeps_queries_separate():
    labels = pd.DataFrame(
        [(2, 10, "Partial"), (1, 10, "Exact"), (1, 11, "Partial"), (1, 12, "Irrelevant")],
        columns=["query_id", "product_id", "label"],
    )

    assert build_qrels(labels) == {1: {10: 2, 11: 1, 12: 0}, 2: {10: 1}}


@pytest.mark.parametrize("second_label", ["Exact", "Partial"], ids=["redundant", "conflicting"])
def test_build_qrels_rejects_duplicate_pairs(second_label):
    labels = pd.DataFrame(
        [(1, 10, "Exact"), (1, 10, second_label)],
        columns=["query_id", "product_id", "label"],
    )

    with pytest.raises(ValueError):
        build_qrels(labels)


def test_build_qrels_rejects_unknown_labels():
    labels = pd.DataFrame(
        [(1, 10, "Relevant")], columns=["query_id", "product_id", "label"]
    )

    with pytest.raises((KeyError, ValueError), match="Relevant"):
        build_qrels(labels)


def test_thresholds_and_evaluation_grades_preserve_judgment_semantics():
    judgments = {10: 2, 11: 1, 12: 0}

    assert get_relevant_ids(judgments, min_grade=2) == {10}
    assert get_relevant_ids(judgments, min_grade=1) == {10, 11}
    assert get_grade(judgments, 12) == 0
    assert get_grade(judgments, 13) is None
    assert get_evaluation_grades([13, 11, 12, 10], judgments) == [0, 1, 0, 2]
    assert judgments == {10: 2, 11: 1, 12: 0}


@pytest.mark.parametrize("grade,gain", [(0, 0), (1, 1), (2, 3)])
def test_exponential_gain(grade, gain):
    assert relevance_gain(grade) == gain
