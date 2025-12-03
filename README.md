# DIGTOBI: Topic-Aware News Recommendation  

DIGTOBI is a probabilistic recommender that combines a topic model over article text with user–topic preferences and a popularity bias (HotDigg). This repository implements a streamlined DIGTOBI pipeline on Hacker News stories, including data collection, preprocessing, EM training, evaluation baselines, and a Next.js dashboard (`dashboard/`).

## Project Layout
- `main.py` – end-to-end pipeline (fetch → preprocess → train → evaluate).
- `preprocessing/` – Hacker News fetcher, text normalization, vocabulary + doc-term builders, synthetic interactions.
- `model/` – DIGTOBI generative model.
- `em/` – EM trainer with multiprocessing and mini-batch support.
- `recommender/` – serving logic with cold-start handling.
- `evaluation/` – ranking metrics and baselines (HOTDIGG, cosine, CTR-style).
- `dashboard/` – Next.js dashboard to inspect training curves, topics, and benchmarks.
- `notebooks/` – quickstart Jupyter notebook.
- `data/` – cached Hacker News JSON and intermediates.
- `artifacts/` (created at runtime) – saved model, metrics, plots.

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py --topics 12 --fetch-limit 150 --top-k 10
```
Artifacts land in `artifacts/` (`digtobi_model.npz`, `training_history.csv`, `evaluation.json`, `loglik.png`, `vocab.json`).

Launch the dashboard after training:
```bash
cd dashboard
npm install
npm run dev
```

## How the Model Works
- **Topic mixture per article (θ):** document–topic distribution learned from word counts.  
- **Word likelihood per topic (β):** topic-specific word distributions.  
- **User–topic preferences (π):** per-user topic affinities derived from interactions.  
- **Popularity bias (η):** document intercept capturing HotDigg-style effects.  
- **Joint likelihood:** text likelihood via PLSA-style mixture; interaction likelihood via user–topic overlap plus popularity.
- **EM Loop:**  
  - **E-step:** responsibilities for topic–word assignments and for user–document interactions (parallelizable per document).  
  - **M-step:** updates β, θ, π, and η with additive smoothing and configurable α weights.  
  - Options: mini-batch scaling, convergence tolerance, early stopping, and multiprocessing.

GPU acceleration is available for the interaction likelihood (PyTorch); install `torch` and pass `--use-gpu`.

## Evaluation
Metrics: Precision@K, Recall@K, Average Hit-Rank, Weighted precision (DCG-style).  
Baselines:  
- **HOTDIGG:** popularity-only ranking.  
- **COS:** cosine similarity using document term vectors.  
- **CTR-style:** dot product of SVD-derived topics with interaction profiles.

Results are stored in `artifacts/evaluation.json`.

## Using Other Datasets
Provide any dataframe with columns `id`, `title`, and optional `text`. Replace the fetcher in `build_dataset` or pass preprocessed text + interactions directly; the vocabulary builder and EM trainer operate on generic inputs. Interactions can be real logs (user, item, weight) instead of the synthetic simulator.

## Saving / Loading
`model.save(path)` and `DigtobiModel.load(path)` persist parameters. Vocabulary and metadata are saved to `artifacts/` automatically. You can reload and serve recommendations without retraining.

## Notebook
`notebooks/digtobi_demo.ipynb` runs a tiny configuration (few topics, mini-batch EM) suitable for interactive experimentation.

## CLI Flags
- `--topics` set the number of latent topics.  
- `--fetch-limit` limit Hacker News stories.  
- `--mini-batch` enable stochastic EM.  
- `--use-gpu` turn on torch-based computations when available.  
- `--top-k` adjust evaluation cutoff.

## GPU & Deployment Notes
- GPU mode requires PyTorch (`pip install torch`) and a CUDA-capable device.  
- For containerization, add a lightweight Dockerfile (not provided by default) pinning the versions in `requirements.txt`.
