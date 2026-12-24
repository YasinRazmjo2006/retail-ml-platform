# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-24

First full release. Seven phases, end-to-end.

### Phase 0 - Project skeleton
- Repository layout, packaging (`pyproject.toml`), Makefile, pre-commit
- GitHub Actions CI (lint + format + test)
- Bilingual README, MIT License, VS Code workspace config

### Phase 1 - Data pipeline
- Loader for UCI Online Retail (541,909 rows)
- Cleaning rules: cancellations, non-products, missing customers
- Derived columns: total_price, date parts
- `prepare_data` pipeline -> `transactions.parquet` (391,153 rows)
- Unit tests for preprocessing

### Phase 2 - Customer segmentation
- RFM feature builder (`compute_rfm`, `transform_rfm`)
- Clustering models: KMeans, GMM, DBSCAN
- Evaluation: silhouette, Davies-Bouldin, Calinski-Harabasz, elbow
- Cluster profiling + rank-based business labels (Champions, Average, At-risk)
- `run_segmentation` pipeline -> artifacts + plots
- Final k=3, silhouette=0.415

### Phase 3 - Churn prediction
- Churn feature builder (13 features) with time-based snapshots
- Label: no purchase in next 90 days
- Time-based train/test split (no leakage)
- Models: LogisticRegression, RandomForest, LightGBM
- Metrics: ROC-AUC, PR-AUC, F1, precision, recall
- `run_churn` pipeline -> best model (LR), ROC-AUC = 0.7449
- Feature importance + plots

### Phase 4 - Product recommender
- Popularity baseline (cold-start)
- Item-item CF via sparse cosine similarity
- Association rules via FP-Growth (mlxtend)
- Hybrid: CF + rules with popularity fallback
- Leave-one-invoice-out temporal split
- Ranking metrics: Recall@K, Precision@K, MAP@K, NDCG@K
- `run_recommender` pipeline -> best model (CF), MAP@10 = 0.0235

### Phase 5 - Sales & demand forecasting
- Daily aggregation (revenue + orders)
- Rolling-origin backtesting with 3 folds (30-day horizon)
- Models: Naive, SARIMA, LightGBM (lags), Prophet
- Metrics: MAE, RMSE, sMAPE
- Best model per target: Prophet for revenue, SARIMA for orders
- 30-day future forecast saved with plots

### Phase 6 - Serving layer
- FastAPI: `/health`, `/models`, `/segment`, `/churn`,
  `/recommend/{id}`, `/forecast/{target}`
- Pydantic schemas
- Streamlit dashboard with 5 tabs
- Dockerfile + docker-compose
- 105 unit tests (API, dashboard, all modules)

### Phase 7 - Final polish (this release)
- Complete English README with badges and results tables
- Full architecture and methodology docs
- Final CHANGELOG
- Version tag `v1.0.0`

---

## Test summary at v1.0.0

```
105 passed, 4 warnings
```

- 2 tests - phase 0 (version)
- 5 tests - phase 1 (preprocessing)
- 12 tests - phase 2 (RFM + segmentation)
- 10 tests - phase 3 (churn features + models)
- 19 tests - phase 4A (metrics, split, popularity)
- 11 tests - phase 4B (CF, rules)
- 5 tests - phase 4C (hybrid)
- 15 tests - phase 5 (forecast metrics, time-series, all 4 models)
- 11 tests - phase 6A (API)
- 2 tests - phase 6B (dashboard)

---

## Known issues

- 4 `RuntimeWarning: invalid value encountered in divide` from
  `mlxtend.frequent_patterns.association_rules` when a rule has zero
  confidence denominator. Harmless (the affected rows are filtered
  out by `min_confidence`), just noisy.
- Windows users may see CRLF/LF warnings from `git add` - cosmetic;
  `.gitattributes` handles the normalization.

---

## Upgrade notes

First release. Nothing to upgrade from.
