"""General utilities for DIGTOBI."""

from __future__ import annotations

import json
import math
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Seed random, numpy, and environmental hash."""

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def normalize_rows(matrix: np.ndarray, smoothing: float = 0.0) -> np.ndarray:
    """Normalize rows to sum to one with optional additive smoothing."""

    if smoothing:
        matrix = matrix + smoothing
    row_sums = matrix.sum(axis=1, keepdims=True) + 1e-12
    return matrix / row_sums


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Stable softmax."""

    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-12)


def save_json(obj: Any, path: Path) -> None:
    """Save JSON to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: Path) -> Any:
    """Load JSON safely."""

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@contextmanager
def timer(name: str) -> Iterator[None]:
    """Context manager to time blocks."""

    start = time.time()
    yield
    elapsed = time.time() - start
    print(f"{name} took {elapsed:.2f}s")


def chunks(seq: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    """Yield pieces of a sequence."""

    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return indices of top-k scores."""

    if k >= len(scores):
        return np.argsort(-scores)
    return np.argpartition(-scores, k)[:k][np.argsort(-scores[np.argpartition(-scores, k)[:k]])]


def logsumexp(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute log-sum-exp for stability."""

    m = np.max(arr, axis=axis, keepdims=True)
    return m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True) + 1e-12)


def cosine_similarity_matrix(matrix: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between rows of the matrix."""

    norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    normed = matrix / norms
    return normed @ normed.T


def exists(path: Path) -> bool:
    """Shortcut for Path existence check."""

    return path.exists()


from .parallel_tools import cpu_count, chunk_sequence  # noqa: E402,F401
