from math import isnan, log2

import pytest

from intelligent_product_search.evaluation.metrics import (
    capped_recall_at_k,
    dcg_at_k,
    idcg_at_k,
    judged_at_k,
    normalized_dcg,
    recall_at_k,
)


@pytest.mark.parametrize(
    "ranked,k,recall,capped,judged",
    [
        pytest.param([10, 11, 12], 3, 1, 1, 1, id="perfect"),
        pytest.param([12, 10, 11], 2, 2 / 3, 1, 1, id="capped-by-k"),
        pytest.param([99, 10, 13, 11], 3, 1 / 3, 1 / 3, 2 / 3, id="partial"),
        pytest.param([13, 99], 2, 0, 0, 1 / 2, id="incorrect"),
        pytest.param([10], 2, 1 / 3, 1 / 2, 1 / 2, id="short"),
        pytest.param([10], 4, 1 / 3, 1 / 3, 1 / 4, id="short-k-above-relevant-count"),
        pytest.param([], 3, 0, 0, 0, id="empty"),
    ],
)
def test_binary_metrics(ranked, k, recall, capped, judged):
    relevant = {10, 11, 12}
    judgments = {10: 2, 11: 2, 12: 2, 13: 0}
    actual = (
        recall_at_k(ranked, relevant, k),
        capped_recall_at_k(ranked, relevant, k),
        judged_at_k(ranked, judgments, k),
    )

    assert actual == pytest.approx((recall, capped, judged))
    assert all(0 <= value <= 1 for value in actual)


def test_zero_relevant_products_leave_recall_undefined():
    assert isnan(recall_at_k([10], set(), 2))
    assert isnan(capped_recall_at_k([10], set(), 2))
    assert judged_at_k([10], {10: 0}, 2) == 0.5
    assert judged_at_k([10], {}, 2) == 0


@pytest.mark.parametrize(
    "grades,k,expected,ideal",
    [
        pytest.param([2, 1, 0], 3, 3 + 1 / log2(3), 3 + 1 / log2(3), id="perfect"),
        pytest.param([0, 2, 1], 2, 3 / log2(3), 3 + 1 / log2(3), id="zero-credit-first"),
        pytest.param([1, 2], 2, 1 + 3 / log2(3), 3 + 1 / log2(3), id="reversed"),
        pytest.param([1], 3, 1, 3 + 1 / log2(3), id="short"),
        pytest.param([0, 0], 2, 0, 3 + 1 / log2(3), id="incorrect"),
        pytest.param([], 2, 0, 3 + 1 / log2(3), id="empty"),
        pytest.param([2, 1], 1, 3, 3, id="cutoff"),
    ],
)
def test_graded_metrics(grades, k, expected, ideal):
    dcg = dcg_at_k(grades, k)
    idcg = idcg_at_k([0, 1, 2], k)

    assert dcg == pytest.approx(expected)
    assert idcg == pytest.approx(ideal)
    assert 0 <= dcg <= idcg
    ndcg = normalized_dcg(dcg, idcg)
    assert ndcg == pytest.approx(expected / ideal)
    assert 0 <= ndcg <= 1


@pytest.mark.parametrize("grades", [[], [0, 0]])
def test_zero_ideal_gain_leaves_ndcg_undefined(grades):
    assert idcg_at_k(grades, 2) == 0
    assert isnan(normalized_dcg(dcg_at_k(grades, 2), 0))


@pytest.mark.parametrize(
    "metric,args",
    [
        (recall_at_k, ([10], {10})),
        (capped_recall_at_k, ([10], {10})),
        (judged_at_k, ([10], {10: 2})),
        (dcg_at_k, ([2],)),
        (idcg_at_k, ([2],)),
    ],
    ids=["recall", "capped", "judged", "dcg", "idcg"],
)
@pytest.mark.parametrize("k", [0, -1, True, 1.5], ids=["zero", "negative", "bool", "fraction"])
def test_metrics_reject_invalid_cutoffs(metric, args, k):
    with pytest.raises((TypeError, ValueError)):
        metric(*args, k)
