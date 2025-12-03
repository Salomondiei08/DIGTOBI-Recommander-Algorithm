"""Interaction simulation and utilities."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split

from src.utils import set_seed


@dataclass
class InteractionData:
    """Container for user-item interactions."""

    interactions: pd.DataFrame
    user_to_idx: Dict[str, int]
    item_to_idx: Dict[int, int]
    idx_to_user: List[str]
    idx_to_item: List[int]
    matrix: sparse.csr_matrix


def simulate_interactions(
    posts: pd.DataFrame,
    num_users: int = 250,
    max_actions: int = 80,
    seed: int = 42,
    min_actions_per_user: int = 15,
) -> pd.DataFrame:
    """Simulate user interactions proportional to story popularity and ensure each user has several interactions."""

    set_seed(seed)
    users = [f"user_{i}" for i in range(num_users)]
    interactions: List[Tuple[str, int, float]] = []
    scores = posts["score"].fillna(1).to_numpy()
    popularity = scores / (scores.sum() + 1e-6)

    # popularity-driven exposure
    for item_id, pop in zip(posts["id"], popularity):
        num_actions = max(1, int(pop * max_actions * num_users))
        for _ in range(num_actions):
            user = random.choice(users)
            weight = 1.0 + random.random() * pop
            interactions.append((user, int(item_id), weight))

    df = pd.DataFrame(interactions, columns=["user", "item", "weight"])

    # ensure each user has at least a few interactions by sampling popular items
    item_ids = posts["id"].tolist()
    for user in users:
        user_count = (df["user"] == user).sum()
        if user_count < min_actions_per_user:
            need = min_actions_per_user - user_count
            extras = random.choices(item_ids, k=need)
            for it in extras:
                df = pd.concat(
                    [df, pd.DataFrame({"user": [user], "item": [int(it)], "weight": [1.0 + random.random()]})],
                    ignore_index=True,
                )
    return df


def build_mappings(interactions: pd.DataFrame) -> Tuple[Dict[str, int], Dict[int, int]]:
    """Create index mappings for users and items."""

    users = sorted(interactions["user"].unique().tolist())
    items = sorted(interactions["item"].unique().tolist())
    user_to_idx = {u: i for i, u in enumerate(users)}
    item_to_idx = {it: i for i, it in enumerate(items)}
    return user_to_idx, item_to_idx


def to_sparse_matrix(interactions: pd.DataFrame, num_users: int, num_items: int) -> sparse.csr_matrix:
    """Convert interactions to CSR matrix."""

    rows = interactions["user_idx"].to_numpy()
    cols = interactions["item_idx"].to_numpy()
    data = interactions["weight"].to_numpy()
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(num_users, num_items), dtype=float)
    return mat


def prepare_interactions(
    interactions: pd.DataFrame, seed: int = 42, min_interactions_per_user: int = 2
) -> Tuple[InteractionData, InteractionData]:
    """Hold out one interaction per user for testing and build sparse matrices."""

    interactions = interactions.copy()
    # filter low-activity users
    counts = interactions["user"].value_counts()
    keep_users = counts[counts >= min_interactions_per_user].index
    interactions = interactions[interactions["user"].isin(keep_users)]

    user_to_idx, item_to_idx = build_mappings(interactions)
    interactions["user_idx"] = interactions["user"].map(user_to_idx)
    interactions["item_idx"] = interactions["item"].map(item_to_idx)

    rng = np.random.default_rng(seed)
    test_rows = []
    train_rows = []
    grouped = interactions.groupby("user")
    for _, group in grouped:
        if len(group) == 0:
            continue
        test_sample = group.sample(n=1, random_state=seed)
        test_rows.append(test_sample)
        train_rows.append(group.drop(test_sample.index))
    test_df = pd.concat(test_rows, ignore_index=True)
    train_df = pd.concat(train_rows, ignore_index=True)

    num_users, num_items = len(user_to_idx), len(item_to_idx)
    train_mat = to_sparse_matrix(train_df, num_users, num_items)
    test_mat = to_sparse_matrix(test_df, num_users, num_items)

    idx_to_user = [None] * num_users
    for u, idx in user_to_idx.items():
        idx_to_user[idx] = u
    idx_to_item = [None] * num_items
    for it, idx in item_to_idx.items():
        idx_to_item[idx] = it

    train = InteractionData(train_df, user_to_idx, item_to_idx, idx_to_user, idx_to_item, train_mat)
    test = InteractionData(test_df, user_to_idx, item_to_idx, idx_to_user, idx_to_item, test_mat)
    return train, test
