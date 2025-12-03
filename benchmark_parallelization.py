"""Benchmark parallel vs serial EM for DIGTOBI."""

from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from em.trainer import EMTrainer
from model.digtobi import DigtobiModel
from preprocessing.fetch_hn import HackerNewsFetcher
from preprocessing.interactions import prepare_interactions, simulate_interactions
from preprocessing.text import preprocess_documents
from preprocessing.vocab import build_vocabulary, doc_word_matrix
from src.config import ARTIFACTS_DIR, DataConfig, ModelConfig, TrainingConfig
from src.utils import set_seed
from src.utils.parallel_tools import cpu_count


RESULTS_DIR = Path("results/parallelization")
PLOTS_DIR = RESULTS_DIR / "plots"
RAW_TIMES = RESULTS_DIR / "raw_times.json"
SPEEDUP_CSV = RESULTS_DIR / "speedup.csv"


def build_dataset(data_cfg: DataConfig):
    fetcher = HackerNewsFetcher(limit=data_cfg.fetch_limit, cache_path=data_cfg.cache_path)
    posts = fetcher.fetch(seed=data_cfg.random_seed)
    text_col = posts["text"] if "text" in posts.columns else posts["title"]
    posts["text_fused"] = posts["title"].fillna("") + " " + text_col.fillna("")
    cleaned, tokenized = preprocess_documents(posts["text_fused"])
    vocab = build_vocabulary(tokenized, min_freq=data_cfg.min_token_freq, max_size=data_cfg.max_vocab_size)
    dtm = doc_word_matrix(tokenized, vocab)
    interactions_df = simulate_interactions(posts, seed=data_cfg.random_seed)
    train_inter, test_inter = prepare_interactions(interactions_df, seed=data_cfg.random_seed)
    return posts, vocab, dtm, train_inter, test_inter


def make_model(model_cfg: ModelConfig, num_items: int, vocab_size: int, num_users: int) -> DigtobiModel:
    return DigtobiModel(
        num_topics=model_cfg.num_topics,
        vocab_size=vocab_size,
        num_users=num_users,
        num_items=num_items,
        alpha_text=model_cfg.alpha_text,
        alpha_interaction=model_cfg.alpha_interaction,
        smoothing=model_cfg.smoothing,
        popularity_strength=model_cfg.popularity_strength,
    )


def run_em_once(
    workers: int,
    parallel: bool,
    data,
    model_cfg: ModelConfig,
    train_cfg: TrainingConfig,
    backend: str,
    chunk_size: int,
) -> Dict[str, float | List[float]]:
    posts, vocab, dtm, train_inter, _ = data
    model = make_model(model_cfg, num_items=dtm.shape[0], vocab_size=dtm.shape[1], num_users=len(train_inter.user_to_idx))
    cfg = TrainingConfig(
        **{
            **train_cfg.__dict__,
            "parallel": parallel,
            "num_workers": workers,
            "parallel_backend": backend,
            "doc_chunk_size": chunk_size,
        }
    )
    start = time.perf_counter()
    trainer = EMTrainer(model, dtm, train_inter.matrix, cfg)
    trainer.run()
    total = time.perf_counter() - start
    return {"workers": workers, "total_time": total, "iter_times": trainer.iter_times}


def plot_timings(results: List[Dict[str, float | List[float]]]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    labels = [str(r["workers"]) for r in results]
    avg_iter = [np.mean(r["iter_times"]) if r["iter_times"] else 0 for r in results]
    plt.figure(figsize=(6, 4))
    plt.bar(labels, avg_iter)
    plt.xlabel("Workers")
    plt.ylabel("Avg iteration time (s)")
    plt.title("EM iteration time vs workers")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "iteration_time.png", dpi=150)

    serial_time = results[0]["total_time"]
    workers = [r["workers"] for r in results]
    speedup = [serial_time / r["total_time"] if r["total_time"] else 0 for r in results]
    efficiency = [s / w for s, w in zip(speedup, workers)]

    plt.figure(figsize=(6, 4))
    plt.plot(workers, speedup, marker="o")
    plt.xlabel("Workers")
    plt.ylabel("Speedup S(p)")
    plt.title("Speedup curve")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "speedup.png", dpi=150)

    plt.figure(figsize=(6, 4))
    plt.plot(workers, efficiency, marker="o")
    plt.xlabel("Workers")
    plt.ylabel("Efficiency E(p)")
    plt.title("Efficiency curve")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "efficiency.png", dpi=150)


def benchmark(fetch_limit: int, topics: int, max_iter: int, backend: str, chunk_size: int) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(42)

    data_cfg = DataConfig(fetch_limit=fetch_limit)
    model_cfg = ModelConfig(num_topics=topics)
    train_cfg = TrainingConfig(max_iter=max_iter, parallel=False, num_workers=1, doc_chunk_size=8)

    dataset = build_dataset(data_cfg)
    worker_settings = [1, 2, 4, cpu_count()]

    results: List[Dict[str, float | List[float]]] = []
    for workers in worker_settings:
        parallel = workers > 1
        res = run_em_once(workers, parallel, dataset, model_cfg, train_cfg, backend, chunk_size)
        results.append(res)

    with RAW_TIMES.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    serial_time = results[0]["total_time"]
    speedup_rows = []
    for res in results:
        workers = res["workers"]
        total = res["total_time"]
        s = serial_time / total if total else 0
        eff = s / workers
        avg_iter = np.mean(res["iter_times"]) if res["iter_times"] else 0
        speedup_rows.append({"workers": workers, "total_time": total, "speedup": s, "efficiency": eff, "avg_iter_time": avg_iter})
    pd.DataFrame(speedup_rows).to_csv(SPEEDUP_CSV, index=False)

    plot_timings(results)
    print(f"Benchmark completed. Results saved to {RESULTS_DIR}")


def parse_args():
    ap = ArgumentParser(description="Benchmark DIGTOBI parallel EM.")
    ap.add_argument("--fetch-limit", type=int, default=200, help="Number of HN posts to fetch.")
    ap.add_argument("--topics", type=int, default=12, help="Number of topics.")
    ap.add_argument("--max-iter", type=int, default=8, help="EM iterations.")
    ap.add_argument("--backend", type=str, choices=["thread", "process"], default="process", help="Parallel backend.")
    ap.add_argument("--doc-chunk", type=int, default=128, help="Document chunk size per worker task.")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    benchmark(args.fetch_limit, args.topics, args.max_iter, args.backend, args.doc_chunk)
