"""Expectation-Maximization trainer for DIGTOBI."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from tqdm import tqdm

from model.digtobi import DigtobiModel
from src.config import TrainingConfig


@dataclass
class EMState:
    """Track EM history."""

    iteration: List[int]
    log_likelihood: List[float]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"iteration": self.iteration, "log_likelihood": self.log_likelihood})


class EMTrainer:
    """Main training loop for DIGTOBI with optional mini-batches and multiprocessing."""

    def __init__(
        self,
        model: DigtobiModel,
        doc_word_matrix: sparse.csr_matrix,
        interactions: sparse.csr_matrix,
        config: TrainingConfig,
    ) -> None:
        self.model = model
        self.doc_word_matrix = doc_word_matrix
        self.interactions = interactions
        self.config = config
        self.state = EMState([], [])
        self.iter_times: List[float] = []

    def _mini_batch_indices(self, total: int) -> Sequence[int]:
        """Sample a batch of indices."""

        if self.config.batch_size >= total:
            return list(range(total))
        return np.random.choice(total, size=self.config.batch_size, replace=False).tolist()

    def run(self) -> DigtobiModel:
        """Execute EM iterations until convergence."""

        best_ll = -math.inf
        patience_counter = 0
        iterator = range(self.config.max_iter)

        for iteration in iterator:
            batch_docs = None
            batch_users = None
            batch_items = None
            if self.config.mini_batch:
                batch_docs = self._mini_batch_indices(self.doc_word_matrix.shape[0])
                if self.config.subsample_users:
                    batch_users = self._mini_batch_indices(min(self.interactions.shape[0], self.config.subsample_users))
                if self.config.subsample_items:
                    batch_items = self._mini_batch_indices(min(self.interactions.shape[1], self.config.subsample_items))

            iter_start = perf_counter()
            word_counts, doc_topic_words, _ = self.model.e_step_words(
                self.doc_word_matrix,
                batch_docs=batch_docs,
                num_workers=self.config.num_workers,
                parallel=self.config.parallel,
                chunk_size=self.config.doc_chunk_size,
                backend=self.config.parallel_backend,
            )
            topic_user_counts, doc_topic_interactions = self.model.e_step_interactions(
                self.interactions, batch_users=batch_users, batch_items=batch_items
            )

            if self.config.mini_batch and batch_docs is not None:
                scale = self.doc_word_matrix.shape[0] / float(len(batch_docs))
                word_counts *= scale
                doc_topic_words *= scale
            if self.config.mini_batch and (batch_users is not None or batch_items is not None):
                sub_matrix = self.interactions
                if batch_users is not None:
                    sub_matrix = sub_matrix[batch_users, :]
                if batch_items is not None:
                    sub_matrix = sub_matrix[:, batch_items]
                denom = sub_matrix.count_nonzero()
                scale_inter = self.interactions.count_nonzero() / max(1e-12, denom)
                topic_user_counts *= scale_inter
                doc_topic_interactions *= scale_inter

            self.model.m_step(word_counts, doc_topic_words, topic_user_counts, doc_topic_interactions)

            ll = self.model.compute_log_likelihood(self.doc_word_matrix, self.interactions)
            self.state.iteration.append(iteration)
            self.state.log_likelihood.append(ll)
            self.iter_times.append(perf_counter() - iter_start)

            if iteration % self.config.log_every == 0:
                print(f"[EM] Iteration {iteration} loglik={ll:.4f}")

            if len(self.state.log_likelihood) > 1:
                prev_ll = self.state.log_likelihood[-2]
                if abs(ll - prev_ll) / (abs(prev_ll) + 1e-12) < self.config.tolerance:
                    print("Converged by tolerance threshold.")
                    break

            if ll > best_ll + self.config.tolerance:
                best_ll = ll
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.config.convergence_patience:
                    print("Early stopping triggered.")
                    break
        return self.model

    def save_history(self) -> None:
        """Persist training history to CSV and plot."""

        if not self.config.history_path:
            return
        self.config.history_path.parent.mkdir(parents=True, exist_ok=True)
        df = self.state.to_frame()
        df.to_csv(self.config.history_path, index=False)
        if self.config.plot_path:
            plt.figure(figsize=(6, 4))
            plt.plot(df["iteration"], df["log_likelihood"], marker="o")
            plt.xlabel("Iteration")
            plt.ylabel("Log-likelihood")
            plt.title("DIGTOBI EM progress")
            plt.tight_layout()
            plt.savefig(self.config.plot_path, dpi=150)
