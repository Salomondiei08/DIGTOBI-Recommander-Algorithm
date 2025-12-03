"""Helpers for CPU-based parallelization."""

from __future__ import annotations

import os
from typing import Iterable, Iterator, List, Sequence, TypeVar


T = TypeVar("T")


def cpu_count(default: int = 2) -> int:
    """Return available CPUs with a sensible default."""

    try:
        return os.cpu_count() or default
    except Exception:
        return default


def chunk_sequence(seq: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    """Yield chunks from a sequence."""

    for i in range(0, len(seq), size):
        yield seq[i : i + size]
