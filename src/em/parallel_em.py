"""Parallel EM runner for DIGTOBI."""

from __future__ import annotations

from typing import Tuple

from em.trainer import EMTrainer
from model.digtobi import DigtobiModel
from src.config import TrainingConfig
from src.utils.parallel_tools import cpu_count
from src.utils import set_seed


def run_parallel_em(
    model: DigtobiModel,
    doc_word_matrix,
    interactions,
    config: TrainingConfig,
    num_workers: int | None = None,
) -> Tuple[DigtobiModel, EMTrainer]:
    """Run EM with multiprocessing per-document E-step."""

    workers = num_workers or config.num_workers or cpu_count()
    updated_cfg = TrainingConfig(**{**config.__dict__, "parallel": True, "num_workers": workers})
    set_seed(updated_cfg.convergence_patience + updated_cfg.batch_size + workers)
    trainer = EMTrainer(model, doc_word_matrix, interactions, updated_cfg)
    trainer.run()
    return model, trainer
