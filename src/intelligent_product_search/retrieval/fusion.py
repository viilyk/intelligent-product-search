import numpy as np

Ranking = tuple[np.ndarray, np.ndarray]

def _finalize_ranking(
    fused_scores: dict[int, float],
    top_k: int,
) -> Ranking:
    ranked = sorted(
        fused_scores.items(),
        key=lambda item: (-item[1], item[0]),
    )[:top_k]

    return (
        np.array([pid for pid, _ in ranked], dtype=np.int64),
        np.array([score for _, score in ranked], dtype=np.float64),
    )


def _validate_top_k(top_k: int) -> None:
    if (
        isinstance(top_k, (bool, np.bool_))
        or not isinstance(top_k, (int, np.integer))
        or top_k < 0
    ):
        raise ValueError(
            "top_k must be a non-negative integer"
        )

    
def reciprocal_rank_fusion(
    sparse: Ranking,
    dense: Ranking,
    *,
    alpha: float = 0.5,
    k: float = 60,
    top_k: int = 50,
) -> Ranking:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

    if not np.isfinite(k) or k < 0:
        raise ValueError("k must be finite and non-negative")

    _validate_top_k(top_k)

    fused_scores: dict[int, float] = {}

    for ranking, weight in (
        (sparse, alpha),
        (dense, 1 - alpha),
    ):
        product_ids, _ = ranking

        for rank, product_id in enumerate(product_ids, start=1):
            pid = int(product_id)
            contribution = weight / (k + rank)

            fused_scores[pid] = (
                fused_scores.get(pid, 0.0) + contribution
            )

    return _finalize_ranking(fused_scores, top_k)

        
def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)

    if scores.size == 0:
        return scores.copy()

    min_score = scores.min()
    max_score = scores.max()

    if min_score == max_score:
        return np.ones_like(scores)

    if (
        min_score < 0 < max_score
        and max_score > np.finfo(np.float64).max + min_score
    ):
        scale = max(abs(min_score), abs(max_score))
        scores = scores / scale
        min_score = scores.min()
        max_score = scores.max()

    return (scores - min_score) / (max_score - min_score)

def weighted_score_fusion(
    sparse: Ranking,
    dense: Ranking,
    *,
    alpha: float = 0.5,
    top_k: int = 50,
) -> Ranking:
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

    _validate_top_k(top_k)

    fused_scores: dict[int, float] = {}

    for ranking, weight in (
        (sparse, alpha),
        (dense, 1 - alpha),
    ):
        product_ids, scores = ranking
        normalized_scores = _min_max_normalize(scores)

        for product_id, score in zip(
            product_ids, normalized_scores, strict=True
        ):
            pid = int(product_id)
            contribution = weight * float(score)

            fused_scores[pid] = (
                fused_scores.get(pid, 0.0) + contribution
            )

    return _finalize_ranking(fused_scores, top_k)
