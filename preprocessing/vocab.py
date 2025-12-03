"""Vocabulary building and document-word matrix construction."""

from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy import sparse


def build_vocabulary(
    tokenized_docs: Sequence[Iterable[str]],
    min_freq: int = 2,
    max_size: int | None = None,
) -> Dict[str, int]:
    """Return a token->index vocabulary."""

    counter: Counter[str] = Counter()
    for doc in tokenized_docs:
        counter.update(doc)
    items = [(tok, freq) for tok, freq in counter.items() if freq >= min_freq]
    items.sort(key=lambda x: (-x[1], x[0]))
    if max_size:
        items = items[:max_size]
    return {tok: idx for idx, (tok, _) in enumerate(items)}


def doc_word_matrix(
    tokenized_docs: Sequence[Iterable[str]], vocab: Dict[str, int]
) -> sparse.csr_matrix:
    """Construct a CSR document-term matrix."""

    rows: List[int] = []
    cols: List[int] = []
    data: List[int] = []
    for doc_idx, doc in enumerate(tokenized_docs):
        counts: Counter[str] = Counter(tok for tok in doc if tok in vocab)
        for tok, count in counts.items():
            rows.append(doc_idx)
            cols.append(vocab[tok])
            data.append(count)
    if not data:
        return sparse.csr_matrix((len(tokenized_docs), len(vocab)), dtype=float)
    matrix = sparse.csr_matrix((data, (rows, cols)), shape=(len(tokenized_docs), len(vocab)), dtype=float)
    return matrix
