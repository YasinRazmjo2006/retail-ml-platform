# Architecture

Detailed component reference for the Retail Intelligence & Recommendation System.

---

## High-level data flow

```
data/raw/Online Retail.xlsx
    |
    v  retail_intel.pipelines.prepare_data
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
Serving layer:  FastAPI  +  Streamlit  +  Docker
```

---

## Layers

### 1. Data layer - `src/retail_intel/data/`

- **`loader.py`** - reads `Online Retail.xlsx` via `pandas.read_excel`,
  normalizes columns to snake_case, parses dates.
- **`preprocessing.py`** - cleaning rules:
  - drop rows with missing `customer_id`
  - drop cancellations (`invoice_no` starting with `C`)
  - drop non-product stock codes (`POST`, `D`, `M`, `PAD`, ...)
  - drop non-positive `quantity` and `unit_price`
  - drop missing `description`
  - add derived: `total_price`, `year`, `month`, `day`, `hour`, `weekday`, `is_weekend`
  - drop duplicates

Output: `data/processed/transactions.parquet`
(391,153 rows after cleaning, from 541,909 raw)

---

### 2. Features layer - `src/retail_intel/features/`

- **`rfm.py`** - `compute_rfm`, `transform_rfm` (log1p on frequency & monetary)
- **`churn.py`** - `compute_churn_features`, `build_churn_dataset` (time-based snapshot)
- **`recommender.py`** - `split_leave_one_invoice_out` (temporal holdout)
- **`time_series.py`** - `aggregate_daily`, `make_folds` (rolling-origin),
  `build_ts_features` (lags, rolling, calendar)

---

### 3. Models layer - `src/retail_intel/models/`

- **`segmentation.py`** - `fit_kmeans`, `fit_gmm`, `fit_dbscan`,
  `profile_clusters`, `assign_labels`
- **`churn.py`** - `fit_logistic`, `fit_random_forest`, `fit_lightgbm`
- **`popularity.py`** - cold-start baseline
- **`cf.py`** - `ItemItemCF` (sparse cosine similarity)
- **`rules.py`** - `AssociationRulesRecommender` (FP-Growth via mlxtend)
- **`hybrid.py`** - `HybridRecommender` (CF + rules + popularity fallback)
- **`naive.py`** - 7-day moving average baseline
- **`sarima.py`** - `SARIMAForecaster` (statsmodels SARIMAX)
- **`lgbm_forecast.py`** - `LightGBMForecaster` (recursive multi-step)
- **`prophet_forecast.py`** - `ProphetForecaster` (optional dependency)

---

### 4. Evaluation layer - `src/retail_intel/evaluation/`

- **`clustering.py`** - silhouette, Davies-Bouldin, Calinski-Harabasz, elbow
- **`churn.py`** - ROC-AUC, PR-AUC, F1, precision, recall, confusion matrix
- **`recommender.py`** - Recall@K, Precision@K, MAP@K, NDCG@K
- **`forecast.py`** - MAE, RMSE, sMAPE

---

### 5. Pipelines - `src/retail_intel/pipelines/`

Each pipeline is a runnable module:

```
python -m retail_intel.pipelines.prepare_data
python -m retail_intel.pipelines.run_segmentation
python -m retail_intel.pipelines.run_churn
python -m retail_intel.pipelines.run_recommender
python -m retail_intel.pipelines.run_forecast
```

Each pipeline:
1. Reads YAML config from `configs/`
2. Fits models
3. Saves model(s) as `.joblib`
4. Saves manifest JSON (seed, metrics, hyperparams)
5. Saves CSV comparison + PNG plots

---

### 6. Serving layer - `src/retail_intel/serving/`

- **`api.py`** - FastAPI app (6 endpoints)
- **`schemas.py`** - Pydantic request/response models

Endpoints documented at `/docs` (Swagger UI).

---

### 7. Dashboard - `src/retail_intel/dashboard/`

- **`app.py`** - Streamlit app with 5 tabs:
  Overview, Segments, Churn, Recommender, Forecast
- Uses cached data loaders
- Charts rendered with matplotlib (server-side)

---

## Reproducibility

- **Random seed:** `42` everywhere (each YAML config)
- **Deterministic splits:** temporal, not random (avoids leakage)
- **Manifest per model:** every trained model writes a `_manifest.json`
  with: seed, hyperparams, dataset stats, metrics, best model name,
  business labels
- **No data in git:** `data/raw/*` and `data/processed/*` are gitignored
- **No model artifacts in git:** `artifacts/*` are gitignored
  (manifests are also gitignored; they can be regenerated)

---

## Dependencies (key)

| Layer | Packages |
|---|---|
| Data | pandas, numpy, pyarrow, openpyxl |
| ML | scikit-learn, lightgbm, xgboost, implicit, mlxtend |
| Time series | statsmodels, prophet |
| Serving | fastapi, uvicorn, pydantic, pydantic-settings |
| Dashboard | streamlit, plotly, matplotlib |
| Testing | pytest, pytest-cov, httpx |
| Lint/format | ruff, pre-commit |

---

## Container architecture

```
docker-compose.yml
|
+-- service: api
|     uvicorn retail_intel.serving.api:app  :8000
|     volumes: data/, artifacts/, configs/
|     healthcheck: curl /health
|
+-- service: dashboard
      streamlit run src/retail_intel/dashboard/app.py  :8501
      volumes: data/, artifacts/, configs/
      depends_on: api
```

Both services share one image (`retail-intelligence:local`),
built from a single `Dockerfile`.
