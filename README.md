# Retail Intelligence & Recommendation System

> An end-to-end machine-learning system for e-commerce analytics:
> customer segmentation, churn prediction, product recommendation, and sales forecasting.

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/tests-105%20passed-brightgreen.svg)](#)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED.svg?logo=docker&logoColor=white)](docker-compose.yml)

[Persian version](README.fa.md)

---

## Overview

This project turns raw transaction records from an online store into
actionable business insight. It is built as a **complete production-style
pipeline**: data ingestion, feature engineering, model training, evaluation,
a REST API, and a BI dashboard - all reproducible and containerized.

The system uses the [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online-retail)
dataset (541,909 transactions, 2010-2011) as its reference dataset, but the
pipeline is generic and can be re-run on any similar transaction log.

---

## What it does

Five ML modules, each solving a real business question:

| Module | Business question | Method |
|---|---|---|
| **Segmentation** | "Who are my customers?" | RFM + KMeans (k=3) |
| **Churn** | "Who is about to leave?" | Time-based split + LR/RF/LightGBM |
| **Recommender** | "What should each customer see next?" | Item-item CF + FP-Growth rules |
| **Forecast** | "What will next month look like?" | SARIMA / Prophet / LightGBM |
| **Serving** | "How do I get this in front of a business user?" | FastAPI + Streamlit + Docker |

---

## Results (on the reference dataset)

### Customer segmentation
| Metric | Value |
|---|---|
| Customers | 4,334 |
| Clusters (k) | 3 |
| Silhouette | 0.415 |
| Business labels | Champions / Average / At-risk |

### Churn prediction
| Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| **Logistic Regression** (best) | **0.7449** | **0.6371** | **0.6805** |
| Random Forest | 0.7378 | 0.6104 | 0.6741 |
| LightGBM | 0.7089 | 0.5825 | 0.6638 |

### Product recommender (leave-one-invoice-out)
| Model | Recall@10 | Precision@10 | MAP@10 | NDCG@10 |
|---|---|---|---|---|
| **Item-item CF** (best) | **0.0272** | **0.0469** | **0.0235** | **0.0533** |
| Hybrid (CF + Rules) | 0.0263 | 0.0464 | 0.0232 | 0.0527 |
| Association Rules | 0.0207 | 0.0390 | 0.0205 | 0.0447 |
| Popularity baseline | 0.0145 | 0.0250 | 0.0103 | 0.0280 |

> Numbers are low in absolute terms - the Online Retail dataset is
> notoriously sparse and highly skewed. What matters is the **relative
> ordering**: CF beats popularity by ~1.9x on MAP, confirming the model
> learned real signal.

### Sales forecasting (3-fold rolling-origin, 30-day horizon)
| Target | Best model | MAE | RMSE | sMAPE |
|---|---|---|---|---|
| `daily_revenue` | **Prophet** | 13,262 | 21,438 | 55.4 |
| `daily_orders` | **SARIMA** | 16.2 | 19.9 | 45.4 |

---

## Architecture

```
data/raw/Online Retail.xlsx
    |
    v prepare_data
data/processed/transactions.parquet
    |
    +--> run_segmentation --> artifacts/models/segmentation.joblib
    |                         + data/processed/rfm.parquet
    +--> run_churn        --> artifacts/models/churn.joblib
    +--> run_recommender  --> artifacts/models/recommender.joblib
    +--> run_forecast     --> artifacts/models/forecast_*.joblib
    |
    v
artifacts/reports/  (plots, CSVs, manifests)
    |
    v
FastAPI (serving)  +  Streamlit dashboard  +  Docker
```

Full architecture: [docs/architecture.md](docs/architecture.md)
Full methodology: [docs/methodology.md](docs/methodology.md)

---

## Quickstart

### Option 1 - Local (Windows / Linux / macOS)

```bash
git clone <your-repo-url> retail-intelligence-system
cd retail-intelligence-system
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
# source .venv/bin/activate   # Linux / macOS
python -m pip install -e ".[dev]"

# 1) Place the raw dataset
#    Download Online Retail.xlsx from UCI:
#    https://archive.ics.uci.edu/dataset/352/online-retail
#    and save it to: data/raw/Online Retail.xlsx

# 2) Run the pipelines (in order)
make data
python -m retail_intel.pipelines.run_segmentation
python -m retail_intel.pipelines.run_churn
python -m retail_intel.pipelines.run_recommender
python -m retail_intel.pipelines.run_forecast

# 3) Serve
make api          # http://localhost:8000
make dashboard    # http://localhost:8501
```

### Option 2 - Docker

```bash
make docker-build
make docker-up
```

Then:
- API: `http://localhost:8000` (Swagger UI at `/docs`)
- Dashboard: `http://localhost:8501`

> **Note for users in Iran:** Docker Hub and Debian APT are IP-blocked.
> The provided `Dockerfile` is already patched to use
> `mirror.arvancloud.ir` for APT. For Docker Hub, set
> `registry-mirrors` in Docker Desktop -> Settings -> Docker Engine.

---

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service health |
| GET | `/models` | List loaded models + manifest info |
| POST | `/segment` | Predict customer segment (by `customer_id` or raw RFM) |
| POST | `/churn` | Predict churn probability (13 features) |
| GET | `/recommend/{customer_id}?k=10` | Top-k product recommendations |
| GET | `/forecast/{target}` | 30-day forecast (`daily_revenue` or `daily_orders`) |

Example:

```bash
curl -X POST http://localhost:8000/segment \
     -H "Content-Type: application/json" \
     -d '{"customer_id": 17850}'
```

---

## Project structure

```
retail-intelligence-system/
|-- configs/              YAML configs for every pipeline
|-- data/
|   |-- raw/              Online Retail.xlsx (gitignored)
|   |-- interim/
|   `-- processed/        transactions.parquet, rfm.parquet
|-- docs/                 Architecture, methodology
|-- notebooks/            (reserved for exploration)
|-- src/retail_intel/
|   |-- data/             loader, preprocessing
|   |-- features/         RFM, churn, recommender, time-series
|   |-- evaluation/       clustering, churn, recommender, forecast
|   |-- models/           segmentation, churn, CF, rules, SARIMA, ...
|   |-- pipelines/        run_*.py  (one per phase)
|   |-- serving/          FastAPI app + Pydantic schemas
|   `-- dashboard/        Streamlit app (5 tabs)
|-- tests/                105 unit tests
|-- artifacts/            models + reports (gitignored)
|-- Dockerfile
|-- docker-compose.yml
|-- Makefile
|-- pyproject.toml
|-- LICENSE
|-- CHANGELOG.md
|-- CONTRIBUTING.md
|-- README.md             (this file)
`-- README.fa.md          Persian version
```

---

## Development

```bash
make format       # ruff format + ruff check --fix
make lint         # ruff check
make test         # pytest (105 tests)
make clean        # remove caches
```

Pre-commit hooks:

```bash
pre-commit install
```

---

## Dataset

- **Name:** Online Retail
- **Source:** UCI Machine Learning Repository
- **URL:** https://archive.ics.uci.edu/dataset/352/online-retail
- **Records:** 541,909 rows
- **Period:** 2010-12-01 to 2011-12-09
- **Store:** UK-based online gift-ware retailer
- **Post-cleaning:** 391,153 rows, 4,334 customers, 3,660 products, 18,402 invoices

The raw file is gitignored. See [data/README.md](data/README.md).

---

## Limitations (honest version)

This is a **reference implementation**, not a production SaaS. Known limits:

1. **Historical data.** Models are trained on 2010-2011 UK data. Results
   do not transfer automatically to today's market or to other stores.
2. **Forecast accuracy is moderate.** Daily revenue has high volatility
   (holidays, bulk orders, seasonality). sMAPE of ~45-55% is realistic for
   this dataset. Prophet/SARIMA still beat naive by 20-30%.
3. **Recommender metrics are low in absolute terms** - inherent to the
   sparse, long-tail nature of the dataset. The relative ordering (CF >
   popularity) is what matters.
4. **Churn label is a business assumption.** "No purchase in next 90 days"
   is one possible definition; different businesses need different
   horizons and definitions.
5. **No online learning.** Retraining requires re-running the pipeline.
6. **No authentication, rate limiting, or multi-tenancy** on the API -
   it is designed for local/internal use.

---

## Future work

- Add MLflow (or a simpler manifest registry) for experiment tracking
- Add Optuna hyperparameter search on top of the current configs
- Add batch scoring endpoint for scoring entire customer tables
- Add persistence for churn/segmentation results to a database
- Add CI to run Docker build + smoke test in GitHub Actions
- Add a "what-if" simulator in the dashboard (change RFM -> see segment)

---

## License

[MIT](LICENSE)

## Contributors

Built as a portfolio-grade end-to-end ML project.
