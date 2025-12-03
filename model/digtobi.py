"""DIGTOBI probabilistic model implementation."""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

try:
    import torch
except Exception:  # pragma: no cover - torch is optional
    torch = None

from src.utils import logsumexp, normalize_rows


def _process_doc_chunk(
    chunk: Sequence[Tuple[int, np.ndarray, np.ndarray]],
    theta: np.ndarray,
    beta: np.ndarray,
) -> Tuple[np.ndarray, Dict[int, np.ndarray], float]:
    """Process a chunk of documents, returning word counts, doc-topic contributions, and partial log-likelihood."""

    topic_word_counts = np.zeros_like(beta)
    doc_topic: Dict[int, np.ndarray] = {}
    partial_ll = 0.0

    for doc_idx, indices, counts in chunk:
        theta_row = theta[doc_idx]
        doc_topic_vec = doc_topic.get(doc_idx, np.zeros(theta_row.shape[0], dtype=float))
        for word_idx, count in zip(indices, counts):
            topic_weights = theta_row * beta[:, word_idx]
            norm = topic_weights.sum() + 1e-12
            resp = topic_weights / norm
            topic_word_counts[:, word_idx] += count * resp
            doc_topic_vec += count * resp
            prob = float(np.dot(theta_row, beta[:, word_idx]))
            partial_ll += count * math.log(prob + 1e-12)
        doc_topic[doc_idx] = doc_topic_vec
    return topic_word_counts, doc_topic, partial_ll


@dataclass
class DigtobiModel:
    """DIGTOBI parameters and inference code."""

    num_topics: int
    vocab_size: int
    num_users: int
    num_items: int
    alpha_text: float = 1.0
    alpha_interaction: float = 0.5
    smoothing: float = 1e-2
    popularity_strength: float = 0.05
    use_torch: bool = False
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.theta = normalize_rows(
            np.random.gamma(100.0, 0.01, size=(self.num_items, self.num_topics)),
            smoothing=self.smoothing,
        )
        self.beta = normalize_rows(
            np.random.gamma(100.0, 0.01, size=(self.num_topics, self.vocab_size)),
            smoothing=self.smoothing,
        )
        self.user_prefs = normalize_rows(
            np.random.gamma(100.0, 0.01, size=(self.num_users, self.num_topics)),
            smoothing=self.smoothing,
        )
        self.popularity = np.zeros(self.num_items, dtype=float)

    def e_step_words(
        self,
        doc_word_matrix: sparse.csr_matrix,
        batch_docs: Optional[Sequence[int]] = None,
        num_workers: int = 1,
        parallel: bool = False,
        chunk_size: int = 8,
        backend: str = "thread",
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """E-step for text: expected counts for topic-word and topic-document."""

        doc_indices = list(batch_docs) if batch_docs is not None else list(range(doc_word_matrix.shape[0]))
        topic_word_counts = np.zeros_like(self.beta)
        topic_doc_counts = np.zeros_like(self.theta)
        partial_ll = 0.0

        def iter_chunks():
            for i in range(0, len(doc_indices), chunk_size):
                sub = doc_indices[i : i + chunk_size]
                payload = []
                for doc_idx in sub:
                    row = doc_word_matrix.getrow(doc_idx)
                    payload.append((doc_idx, row.indices, row.data))
                yield payload

        executed_parallel = False
        if parallel and num_workers > 1 and len(doc_indices) > 1:
            try:
                from functools import partial

                worker_fn = partial(_process_doc_chunk, theta=self.theta, beta=self.beta)
                Executor = ThreadPoolExecutor if backend == "thread" else ProcessPoolExecutor
                with Executor(max_workers=num_workers) as executor:
                    for partial_word_counts, doc_topic_local, ll in executor.map(worker_fn, iter_chunks()):
                        topic_word_counts += partial_word_counts
                        partial_ll += ll
                        for doc_idx, vec in doc_topic_local.items():
                            topic_doc_counts[doc_idx] += vec
                executed_parallel = True
            except PermissionError:
                executed_parallel = False

        if not executed_parallel:
            for chunk in iter_chunks():
                pwc, dtc, ll = _process_doc_chunk(chunk, self.theta, self.beta)
                topic_word_counts += pwc
                partial_ll += ll
                for doc_idx, vec in dtc.items():
                    topic_doc_counts[doc_idx] += vec
        return topic_word_counts, topic_doc_counts, partial_ll

    def e_step_interactions(
        self,
        interactions: sparse.csr_matrix,
        batch_users: Optional[Sequence[int]] = None,
        batch_items: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """E-step for interactions: expected topic counts for documents and users."""

        user_indices = list(batch_users) if batch_users is not None else list(range(interactions.shape[0]))
        item_indices = set(batch_items) if batch_items is not None else None

        topic_doc_counts = np.zeros_like(self.theta)
        topic_user_counts = np.zeros_like(self.user_prefs)

        for u in user_indices:
            row = interactions.getrow(u)
            indices = row.indices
            counts = row.data
            for item_idx, weight in zip(indices, counts):
                if item_indices and item_idx not in item_indices:
                    continue
                resp = self.user_prefs[u] * self.theta[item_idx]
                norm = resp.sum() + 1e-12
                resp = resp / norm
                topic_user_counts[u] += weight * resp
                topic_doc_counts[item_idx] += weight * resp
        return topic_user_counts, topic_doc_counts

    def m_step(
        self,
        word_counts: np.ndarray,
        doc_topic_from_words: np.ndarray,
        topic_user_counts: np.ndarray,
        doc_topic_from_interactions: np.ndarray,
    ) -> None:
        """Update parameters given expected counts."""

        self.beta = normalize_rows(word_counts, smoothing=self.smoothing)

        theta_counts = self.alpha_text * doc_topic_from_words + self.alpha_interaction * doc_topic_from_interactions
        self.theta = normalize_rows(theta_counts, smoothing=self.smoothing)

        self.user_prefs = normalize_rows(topic_user_counts, smoothing=self.smoothing)

        interaction_strength = doc_topic_from_interactions.sum(axis=1)
        if interaction_strength.size:
            self.popularity = self.popularity_strength * np.log1p(interaction_strength)

    def compute_log_likelihood(
        self, doc_word_matrix: sparse.csr_matrix, interactions: sparse.csr_matrix
    ) -> float:
        """Compute joint log likelihood of words and interactions."""

        # Word likelihood
        ll_words = 0.0
        for d in range(doc_word_matrix.shape[0]):
            row = doc_word_matrix.getrow(d)
            for w, c in zip(row.indices, row.data):
                prob = np.dot(self.theta[d], self.beta[:, w])
                ll_words += c * math.log(prob + 1e-12)

        # Interaction likelihood using softmax over documents
        if torch is not None and self.use_torch:
            prefs = torch.tensor(self.user_prefs, device=self.device, dtype=torch.float32)
            theta = torch.tensor(self.theta, device=self.device, dtype=torch.float32)
            pop = torch.tensor(self.popularity, device=self.device, dtype=torch.float32)
            scores = prefs @ theta.T + pop
            log_probs = scores - torch.logsumexp(scores, dim=1, keepdim=True)
            coo = interactions.tocoo()
            vals = torch.tensor(coo.data, device=self.device, dtype=torch.float32)
            rows = torch.tensor(coo.row, device=self.device, dtype=torch.long)
            cols = torch.tensor(coo.col, device=self.device, dtype=torch.long)
            ll_interactions = (vals * log_probs[rows, cols]).sum().item()
        else:
            scores = self.user_prefs @ self.theta.T
            scores = scores + self.popularity.reshape(1, -1)
            log_probs = scores - logsumexp(scores, axis=1)
            coo = interactions.tocoo()
            vals = coo.data
            ll_interactions = float((vals * log_probs[coo.row, coo.col]).sum())

        return ll_words + ll_interactions

    def save(self, path: str) -> None:
        """Persist parameters to disk."""

        np.savez(
            path,
            theta=self.theta,
            beta=self.beta,
            user_prefs=self.user_prefs,
            popularity=self.popularity,
            num_topics=self.num_topics,
        )

    @classmethod
    def load(cls, path: str, **kwargs: Dict[str, float]) -> "DigtobiModel":
        """Load model parameters from disk."""

        data = np.load(path, allow_pickle=True)
        num_topics = int(data["num_topics"])
        theta = data["theta"]
        beta = data["beta"]
        user_prefs = data["user_prefs"]
        popularity = data["popularity"]
        model = cls(
            num_topics=num_topics,
            vocab_size=beta.shape[1],
            num_users=user_prefs.shape[0],
            num_items=theta.shape[0],
            **kwargs,
        )
        model.theta = theta
        model.beta = beta
        model.user_prefs = user_prefs
        model.popularity = popularity
        return model
