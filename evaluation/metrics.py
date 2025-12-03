"""Ranking metrics for recommender evaluation."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import sparse


def _user_truth(items: sparse.csr_matrix, user_idx: int) -> set[int]:
    row = items.getrow(user_idx)
    return set(row.indices.tolist())


def precision_at_k(preds: Sequence[int], truth: Iterable[int], k: int) -> float:
    """Precision@K."""

    if not preds:
        return 0.0
    top = set(preds[:k])
    truth_set = set(truth)
    return len(top & truth_set) / float(k)


def recall_at_k(preds: Sequence[int], truth: Iterable[int], k: int) -> float:
    """Recall@K."""

    truth_set = set(truth)
    if not truth_set:
        return 0.0
    top = set(preds[:k])
    return len(top & truth_set) / float(len(truth_set))


def average_hit_rank(preds: Sequence[int], truth: Iterable[int], k: int) -> float:
    """Average reciprocal rank for hits within top K."""

    truth_set = set(truth)
    for idx, item in enumerate(preds[:k], start=1):
        if item in truth_set:
            return 1.0 / idx
    return 0.0


def weighted_precision(preds: Sequence[int], truth: Iterable[int], k: int) -> float:
    """Log-discounted precision (DCG-style)."""

    truth_set = set(truth)
    score = 0.0
    for i, item in enumerate(preds[:k], start=1):
        if item in truth_set:
            score += 1.0 / np.log2(i + 1)
    return score


def evaluate_predictions(
    predictions: Dict[int, List[int]],
    interactions: sparse.csr_matrix,
    k: int = 10,
) -> Dict[str, float]:
    """Aggregate metrics across users."""

    precisions: List[float] = []
    recalls: List[float] = []
    hit_ranks: List[float] = []
    weighted: List[float] = []

    for user_idx, preds in predictions.items():
        truth = _user_truth(interactions, user_idx)
        precisions.append(precision_at_k(preds, truth, k))
        recalls.append(recall_at_k(preds, truth, k))
        hit_ranks.append(average_hit_rank(preds, truth, k))
        weighted.append(weighted_precision(preds, truth, k))

    return {
        "precision": float(np.mean(precisions)) if precisions else 0.0,
        "recall": float(np.mean(recalls)) if recalls else 0.0,
        "average_hit_rank": float(np.mean(hit_ranks)) if hit_ranks else 0.0,
        "weighted_precision": float(np.mean(weighted)) if weighted else 0.0,
    }
