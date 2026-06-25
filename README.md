# Banking Intent Classifier

Fine-tuned ALBERT-base on [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets) — classifies customer banking queries into 77 intents with ~93% accuracy.

## Architecture

```
Frontend (React + nginx)  :5173
  → API (Fastify / Node)  :3000
      → Model (FastAPI / Python)  :8000
```

Three services wired together in `docker-compose.yml`. The frontend calls the Node API, which validates input and proxies to the Python model service.

## Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) — for `docker compose`
- [uv](https://docs.astral.sh/uv/getting-started/installation/) — for local Python dev
- A trained model in `model/weights/` (committed to git; re-run `train.py` to retrain)

## Why training runs locally (not in Docker)

The fine-tuned ALBERT-base model is ~47 MB — small enough to commit directly to the repo (under GitHub's 100 MB file limit). The weights live in `model/weights/` and are tracked in git, so anyone who clones the repo gets a working model without running training.

Training still runs locally rather than inside Docker to keep the Docker image slim: the GPU stack (CUDA PyTorch, ~3 GB) is only needed once to produce the weights. The serving image installs only CPU PyTorch + FastAPI, which is a fraction of the size.

Result: weights committed to git (no training step needed on first `docker compose up`), slim Docker image (no CUDA).

## Quick start with Docker

```bash
# Weights are committed to git — no training required on first run.
docker compose up --build

# Optional: retrain the model (requires a GPU, ~5-10 min), then rebuild to serve it.
uv sync
uv run python model/train.py         # fine-tunes ALBERT-base, saves weights to model/weights/
docker compose up --build
```

Open http://localhost:5173 and type a banking query.

## Local development (no Docker)

```bash
uv sync                                          # install all deps (CUDA torch on Windows, CPU on Linux)

uv run python scripts/data_prep.py               # prepare data splits
uv run python model/train.py                     # GPU training (10 epochs, ~3 min RTX 4090+)
uv run python model/train.py --epochs 3          # quicker run for testing
uv run python model/baseline.py                  # TF-IDF baseline for comparison
uv run python model/evaluate.py                  # test-set metrics + error analysis
uv run python model/predict.py "lost my card"    # single prediction from CLI

# Model service only
uv run uvicorn serve:app --port 8000 --app-dir model
```

TensorBoard logs are written to `model/artifacts/tensorboard/`. View with:

```bash
uv run tensorboard --logdir model/artifacts/tensorboard
```

## Tests

```bash
uv run pytest                   # all tests + coverage (threshold: 80%)
uv run pytest -x                # stop on first failure
```

## Project structure

```
model/              Python model harness
  train.py          fine-tune ALBERT-base with HuggingFace Trainer
  evaluate.py       test-set metrics + per-class error analysis
  predict.py        Classifier class (inference + similar examples)
  serve.py          FastAPI service wrapping Classifier
  baseline.py       TF-IDF + LogReg baseline
  config.py         shared paths and constants
  data.py           CSV loading helpers
  weights/          fine-tuned model + tokenizer + embedding index (committed to git)
  artifacts/        transient training outputs (gitignored)
    reports/        JSON metrics, error CSVs
    tensorboard/    TensorBoard event files

api/                Fastify API (Node 22)
  server.js         input validation + proxy to model service

frontend/           React UI
  src/
    App.jsx         main component
    api.js          fetch wrapper with mock fallback
  nginx.conf        SPA serving + /api/ proxy

scripts/
  data_prep.py      download + split BANKING77

tests/              pytest suite (model layer)
  conftest.py       shared fixtures
  helpers.py        fake HF model/tokenizer

data/
  raw/              original PolyAI CSVs (auto-downloaded)
  processed/        train/val/test splits + augmented variant

exploration.ipynb   experiment notebook (EDA, training, plots)
docker-compose.yml  three-service stack
pyproject.toml      Python deps (uv)
```
