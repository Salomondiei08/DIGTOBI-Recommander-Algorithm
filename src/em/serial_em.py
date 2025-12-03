"""Serial EM runner wrapper for DIGTOBI."""

from __future__ import annotations

from typing import Tuple

from em.trainer import EMTrainer
from model.digtobi import DigtobiModel
from src.config import TrainingConfig
from src.utils import set_seed


def run_serial_em(
    model: DigtobiModel,
    doc_word_matrix,
    interactions,
    config: TrainingConfig,
) -> Tuple[DigtobiModel, EMTrainer]:
    """Run EM in single-thread mode and return model and trainer."""

    config = TrainingConfig(**{**config.__dict__, "parallel": False, "num_workers": 1})
    set_seed(config.convergence_patience + config.batch_size)  # deterministic seeding tweak
    trainer = EMTrainer(model, doc_word_matrix, interactions, config)
    trainer.run()
    return model, trainer
