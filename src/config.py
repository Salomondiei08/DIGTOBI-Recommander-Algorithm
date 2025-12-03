"""Configuration objects for DIGTOBI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


@dataclass
class DataConfig:
    """Dataset acquisition and preprocessing configuration."""

    dataset: str = "hackernews"
    fetch_limit: int = 400
    cache_path: Path = DATA_DIR / "hn_posts.json"
    min_token_freq: int = 2
    max_vocab_size: Optional[int] = 5000
    random_seed: int = 42


@dataclass
class ModelConfig:
    """Hyperparameters for the DIGTOBI model."""

    num_topics: int = 4
    alpha_text: float = 0.1
    alpha_interaction: float = 1.5
    smoothing: float = 1e-3
    popularity_strength: float = 1.5
    use_torch: bool = False
    device: str = "cpu"


@dataclass
class TrainingConfig:
    """Training loop configuration for EM."""

    max_iter: int = 60
    tolerance: float = 1e-4
    mini_batch: bool = False
    batch_size: int = 120
    num_workers: int = 4
    parallel: bool = False
    doc_chunk_size: int = 128
    parallel_backend: str = "process"  # "thread" or "process"
    log_every: int = 1
    save_path: Path = ARTIFACTS_DIR / "digtobi_model.npz"
    history_path: Path = ARTIFACTS_DIR / "training_history.csv"
    plot_path: Path = ARTIFACTS_DIR / "loglik.png"
    enable_progress: bool = True
    early_stop_rounds: Optional[int] = 5
    subsample_users: Optional[int] = None
    subsample_items: Optional[int] = None
    convergence_patience: int = 5
    lr_popularity: float = 0.05
    mini_batch_decay: float = 0.7
    mini_batch_offset: float = 10.0


@dataclass
class RecommenderConfig:
    """Configuration for the recommender engine."""

    top_k: int = 10
    cold_start_weight: float = 0.5
    popularity_fallback: bool = True
    allow_gpu: bool = False
    exploration_epsilon: float = 0.0


def ensure_directories(paths: List[Path]) -> None:
    """Create directories if missing."""

    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def default_configs() -> tuple[DataConfig, ModelConfig, TrainingConfig, RecommenderConfig]:
    """Return default configuration tuple."""

    ensure_directories([DATA_DIR, ARTIFACTS_DIR])
    return DataConfig(), ModelConfig(), TrainingConfig(), RecommenderConfig()
