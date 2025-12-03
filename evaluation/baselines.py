"""Simple baselines for DIGTOBI evaluation."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize


def hotdigg_ranking(interactions: sparse.csr_matrix) -> np.ndarray:
    """Return item indices ranked purely by popularity."""

    popularity = np.asarray(interactions.sum(axis=0)).ravel()
    return np.argsort(-popularity)


def cosine_baseline(interactions: sparse.csr_matrix, doc_vectors: np.ndarray, top_k: int = 10) -> Dict[int, List[int]]:
    """Recommend by cosine similarity between user profiles and document vectors."""

    doc_norm = normalize(doc_vectors)
    predictions: Dict[int, List[int]] = {}
    for u in range(interactions.shape[0]):
        user_vec = interactions.getrow(u).toarray().ravel()
        if user_vec.sum() == 0:
            sims = doc_norm.sum(axis=0)
        else:
            profile = user_vec @ doc_norm
            sims = profile @ doc_norm.T
        best = np.argsort(-sims)[:top_k]
        predictions[u] = best.tolist()
    return predictions


def ctr_baseline(
    interactions: sparse.csr_matrix,
    doc_topic_matrix: np.ndarray,
    top_k: int = 10,
) -> Dict[int, List[int]]:
    """Topic-interaction baseline using dot product of user and topic vectors."""

    user_topic = normalize(interactions @ doc_topic_matrix)
    scores = user_topic @ doc_topic_matrix.T
    preds: Dict[int, List[int]] = {}
    for u in range(scores.shape[0]):
        preds[u] = np.argsort(-scores[u])[:top_k].tolist()
    return preds
