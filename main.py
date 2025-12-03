"""Command-line entrypoint for running DIGTOBI end-to-end."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from dashboard import app as dashboard_app  # noqa: F401
from em.trainer import EMTrainer
from evaluation.baselines import cosine_baseline, ctr_baseline, hotdigg_ranking
from evaluation.metrics import evaluate_predictions
from model.digtobi import DigtobiModel
from preprocessing.fetch_hn import HackerNewsFetcher
from preprocessing.interactions import InteractionData, prepare_interactions, simulate_interactions
from preprocessing.text import preprocess_documents
from preprocessing.vocab import build_vocabulary, doc_word_matrix
from recommender.engine import DigtobiRecommender, RecommenderArtifacts
from src.config import ARTIFACTS_DIR, DataConfig, ModelConfig, TrainingConfig, default_configs, ensure_directories
from src.utils import save_json, set_seed


def build_dataset(data_cfg: DataConfig) -> tuple[pd.DataFrame, Dict[str, int], sparse.csr_matrix, InteractionData, InteractionData]:
    """Fetch data, preprocess text, and generate interactions."""

    fetcher = HackerNewsFetcher(limit=data_cfg.fetch_limit, cache_path=data_cfg.cache_path)
    posts = fetcher.fetch(seed=data_cfg.random_seed)
    text_col = posts["text"] if "text" in posts.columns else ""
    if isinstance(text_col, str):
        text_col = pd.Series([text_col] * len(posts))
    posts["text_fused"] = posts["title"].fillna("") + " " + text_col.fillna("")

    cleaned, tokenized = preprocess_documents(posts["text_fused"])
    posts["cleaned"] = cleaned

    vocab = build_vocabulary(tokenized, min_freq=data_cfg.min_token_freq, max_size=data_cfg.max_vocab_size)
    dtm = doc_word_matrix(tokenized, vocab)

    interactions_df = simulate_interactions(posts, seed=data_cfg.random_seed)
    train_inter, test_inter = prepare_interactions(interactions_df, seed=data_cfg.random_seed)

    save_json(vocab, ARTIFACTS_DIR / "vocab.json")
    meta = {
        "num_posts": len(posts),
        "vocab_size": len(vocab),
        "num_interactions": len(interactions_df),
        "num_users": len(train_inter.user_to_idx),
        "num_items": len(train_inter.item_to_idx),
    }
    save_json(meta, ARTIFACTS_DIR / "metadata.json")

    return posts, vocab, dtm, train_inter, test_inter


def train_model(
    posts: pd.DataFrame,
    vocab: Dict[str, int],
    doc_word_mat: sparse.csr_matrix,
    train_inter: InteractionData,
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
) -> DigtobiModel:
    """Initialize and train a DIGTOBI model."""

    model = DigtobiModel(
        num_topics=model_cfg.num_topics,
        vocab_size=doc_word_mat.shape[1],
        num_users=len(train_inter.user_to_idx),
        num_items=doc_word_mat.shape[0],
        alpha_text=model_cfg.alpha_text,
        alpha_interaction=model_cfg.alpha_interaction,
        smoothing=model_cfg.smoothing,
        popularity_strength=model_cfg.popularity_strength,
        use_torch=model_cfg.use_torch,
        device=model_cfg.device,
    )

    trainer = EMTrainer(
        model=model,
        doc_word_matrix=doc_word_mat,
        interactions=train_inter.matrix,
        config=train_cfg,
    )
    trainer.run()
    trainer.save_history()
    model.save(str(train_cfg.save_path))
    return model


def evaluate_model(
    model: DigtobiModel,
    test_inter: InteractionData,
    top_k: int = 10,
) -> Dict[str, float]:
    """Evaluate model recommendations on held-out interactions."""

    artifacts = RecommenderArtifacts(
        user_to_idx=test_inter.user_to_idx,
        item_to_idx=test_inter.item_to_idx,
        idx_to_item=test_inter.idx_to_item,
    )
    recommender = DigtobiRecommender(model, artifacts, popularity=model.popularity)

    predictions: Dict[int, List[int]] = {}
    for user_id, u_idx in artifacts.user_to_idx.items():
        top_items = recommender.recommend(user_id, top_k=top_k)
        predictions[u_idx] = [item for item, _ in top_items]

    return evaluate_predictions(predictions, test_inter.matrix, k=top_k)


def evaluate_baselines(
    doc_word_mat: sparse.csr_matrix,
    train_inter: InteractionData,
    test_inter: InteractionData,
    top_k: int = 10,
    num_topics: int = 20,
) -> Dict[str, Dict[str, float]]:
    """Compute baseline metrics."""

    doc_vectors = doc_word_mat.toarray()
    if doc_vectors.shape[1] == 0:
        return {"hotdigg": {}, "cosine": {}, "ctr": {}}

    pop_rank = hotdigg_ranking(train_inter.matrix)
    pop_preds = {u: pop_rank[:top_k].tolist() for u in range(train_inter.matrix.shape[0])}
    hot_metrics = evaluate_predictions(pop_preds, test_inter.matrix, k=top_k)

    cos_preds = cosine_baseline(train_inter.matrix, doc_vectors, top_k=top_k)
    cos_metrics = evaluate_predictions(cos_preds, test_inter.matrix, k=top_k)

    n_components = max(2, min(num_topics, max(2, doc_vectors.shape[1] - 1)))
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    doc_topics = svd.fit_transform(doc_vectors)
    ctr_preds = ctr_baseline(train_inter.matrix, doc_topics, top_k=top_k)
    ctr_metrics = evaluate_predictions(ctr_preds, test_inter.matrix, k=top_k)

    return {"hotdigg": hot_metrics, "cosine": cos_metrics, "ctr": ctr_metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the DIGTOBI recommender pipeline.")
    parser.add_argument("--topics", type=int, default=None, help="Number of latent topics.")
    parser.add_argument("--fetch-limit", type=int, default=None, help="Number of Hacker News stories to fetch.")
    parser.add_argument("--mini-batch", action="store_true", help="Enable mini-batch EM.")
    parser.add_argument("--use-gpu", action="store_true", help="Use GPU acceleration when torch is available.")
    parser.add_argument("--top-k", type=int, default=10, help="Top K cutoff for evaluation.")
    parser.add_argument("--parallel", action="store_true", help="Enable parallel E-step.")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers.")
    parser.add_argument("--doc-chunk", type=int, default=None, help="Document chunk size for parallel E-step.")
    parser.add_argument(
        "--parallel-backend",
        type=str,
        choices=["thread", "process"],
        default=None,
        help="Backend for parallel E-step.",
    )
    return parser.parse_args()


def main() -> None:
    ensure_directories([ARTIFACTS_DIR])
    args = parse_args()
    data_cfg, model_cfg, train_cfg, _ = default_configs()
    if args.topics:
        model_cfg.num_topics = args.topics
    if args.fetch_limit:
        data_cfg.fetch_limit = args.fetch_limit
    if args.mini_batch:
        train_cfg.mini_batch = True
    if args.use_gpu:
        model_cfg.use_torch = True
        model_cfg.device = "cuda" if model_cfg.device != "cuda" else model_cfg.device
    if args.parallel:
        train_cfg.parallel = True
    if args.workers:
        train_cfg.num_workers = args.workers
    if args.doc_chunk:
        train_cfg.doc_chunk_size = args.doc_chunk
    if args.parallel_backend:
        train_cfg.parallel_backend = args.parallel_backend

    set_seed(data_cfg.random_seed)

    posts, vocab, dtm, train_inter, test_inter = build_dataset(data_cfg)
    model = train_model(posts, vocab, dtm, train_inter, model_cfg, train_cfg)

    metrics = evaluate_model(model, test_inter, top_k=args.top_k)
    baselines = evaluate_baselines(dtm, train_inter, test_inter, top_k=args.top_k, num_topics=model_cfg.num_topics)

    results = {"digtobi": metrics, **baselines}
    save_json(results, ARTIFACTS_DIR / "evaluation.json")

    print("Evaluation:", results)


if __name__ == "__main__":
    main()
