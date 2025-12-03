"""Recommendation engine for DIGTOBI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.utils import softmax, topk_indices


@dataclass
class RecommenderArtifacts:
    """Artifacts required to generate recommendations."""

    user_to_idx: Dict[str, int]
    item_to_idx: Dict[int, int]
    idx_to_item: List[int]


class DigtobiRecommender:
    """Serve recommendations using a trained DIGTOBI model."""

    def __init__(self, model, artifacts: RecommenderArtifacts, popularity: Optional[np.ndarray] = None) -> None:
        self.model = model
        self.artifacts = artifacts
        self.popularity = popularity if popularity is not None else np.zeros(model.num_items)
        self.global_user = self.model.user_prefs.mean(axis=0)
        self.global_topic = self.model.theta.mean(axis=0)

    def _score_known_user(self, user_idx: int, item_indices: np.ndarray) -> np.ndarray:
        prefs = self.model.user_prefs[user_idx]
        topics = self.model.theta[item_indices]
        pop = self.popularity[item_indices]
        return (prefs @ topics.T) + pop

    def _score_new_user(self, item_indices: np.ndarray) -> np.ndarray:
        topics = self.model.theta[item_indices]
        pop = self.popularity[item_indices]
        return (self.global_user @ topics.T) + pop

    def recommend(
        self,
        user_id: str,
        candidate_items: Optional[Sequence[int]] = None,
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Recommend items for both warm and cold users."""

        user_known = user_id in self.artifacts.user_to_idx
        if candidate_items is None:
            item_indices = np.arange(self.model.num_items)
        else:
            item_indices = np.array(
                [self.artifacts.item_to_idx.get(item, -1) for item in candidate_items], dtype=int
            )
            valid_mask = item_indices >= 0
            if not valid_mask.any():
                # cold-start items only: rely on popularity ranking
                sorted_candidates = sorted(candidate_items, reverse=True)
                return list(zip(sorted_candidates[:top_k], [0.0] * min(top_k, len(sorted_candidates))))
            item_indices = item_indices[valid_mask]

        if user_known:
            user_idx = self.artifacts.user_to_idx[user_id]
            scores = self._score_known_user(user_idx, item_indices)
        else:
            scores = self._score_new_user(item_indices)

        top_indices = topk_indices(scores, min(top_k, len(scores)))
        ranked_items = [self.artifacts.idx_to_item[item_indices[idx]] for idx in top_indices]
        ranked_scores = scores[top_indices]
        return list(zip(ranked_items, ranked_scores.tolist()))

    def recommend_new_item(self, user_id: str, item_topic: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        """Recommend brand-new content by inferring topic mixture."""

        user_known = user_id in self.artifacts.user_to_idx
        user_vec = self.model.user_prefs[self.artifacts.user_to_idx[user_id]] if user_known else self.global_user
        score = float(np.dot(user_vec, item_topic))
        return [("new_item", score)]

    def rank_matrix(self) -> np.ndarray:
        """Compute full user-item score matrix."""

        scores = self.model.user_prefs @ self.model.theta.T
        return scores + self.popularity.reshape(1, -1)
