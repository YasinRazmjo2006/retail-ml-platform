# Methodology

Detailed methodology for each of the five ML modules.

---

## 1. Customer segmentation (Phase 2)

### Features

Per-customer RFM:

- **Recency** - days since last purchase (from `max(invoice_date) + 1`)
- **Frequency** - number of unique invoices
- **Monetary** - sum of `total_price`

`frequency` and `monetary` are `log1p`-transformed before scaling
(they are heavily right-skewed). Then `StandardScaler`.

### Algorithms compared

| Algorithm | Configuration |
|---|---|
| KMeans | k = 2..8, `n_init=10`, `random_state=42` |
| GaussianMixture | k = best-k-by-silhouette |
| DBSCAN | eps = 0.5, min_samples = 10 |

### Selection

Best k by **silhouette score** (Davies-Bouldin used for confirmation).
Final k = 3 on this dataset.

### Cluster profiling & business labels

Clusters are profiled by mean and median RFM. Labels assigned by
ranking clusters on Recency (ascending - recent = best),
Frequency (descending), Monetary (descending), then summing ranks:

| Rank sum | Label |
|---|---|
| lowest | Champions |
| ... | Loyal / Average / Low-activity |
| highest | At-risk |

### Outputs

- `artifacts/models/segmentation.joblib` (scaler + model + labels)
- `artifacts/models/segmentation_manifest.json`
- `data/processed/rfm.parquet` (per-customer RFM + cluster + label)
- `artifacts/reports/segmentation_*.png` (elbow, silhouette, scatter, heatmap)
- `artifacts/reports/segmentation_comparison.csv`

---

## 2. Churn prediction (Phase 3)

### Label definition

For a given **snapshot date** `T` and **horizon** `H` (default 90 days):

```
churned(customer) = 1   if no invoice in (T, T + H]
                  = 0   otherwise
```

Each customer must have had at least one invoice in `<= T` to be in the
dataset for that snapshot.

### Time-based split (no leakage)

| Snapshot | Train end | Label window |
|---|---|---|
| `train` = 2011-06-09 | data <= 2011-06-09 | 2011-06-10 -> 2011-09-08 |
| `test` = 2011-09-09 | data <= 2011-09-09 | 2011-09-10 -> 2011-12-08 |

Features for a customer at snapshot `T` are computed **only from
transactions `<= T`**. Labels use only future transactions. This
guarantees no leakage.

### Features (13)

`recency`, `tenure_days`, `frequency`, `monetary`,
`n_distinct_products`, `n_distinct_countries`, `n_lines`, `n_invoices`,
`avg_items_per_invoice`, `avg_days_between`, `std_days_between`,
`weekend_ratio`, `n_active_months`.

### Models

| Model | Config |
|---|---|
| Logistic Regression | `max_iter=1000`, `random_state=42` |
| Random Forest | `n_estimators=200`, `max_depth=8`, `min_samples_leaf=10` |
| LightGBM | `n_estimators=200`, `lr=0.05`, `max_depth=6`, `num_leaves=31` |

### Metrics

- ROC-AUC (primary, for ranking)
- PR-AUC (for imbalanced)
- F1, Precision, Recall at threshold = 0.5
- Confusion matrix (TN, FP, FN, TP)

### Result on this dataset

Logistic Regression wins (ROC-AUC = 0.7449), interestingly beating
LightGBM. This is common with small tabular data (n_train = 2,785)
and calibrated logistic features.

### Outputs

- `artifacts/models/churn.joblib` (best model + scaler + feature_names + threshold)
- `artifacts/models/churn_manifest.json`
- `artifacts/reports/churn_*.png` (ROC, PR, feature importance, confusion)
- `artifacts/reports/churn_comparison.csv`

---

## 3. Product recommender (Phase 4)

### Temporal split

**Leave-one-invoice-out** per customer:

1. For each customer, sort invoices by date
2. Hold out the **last invoice**
3. All previous invoices -> train
4. Customers with zero train items are dropped from evaluation

Result on this dataset: 2,829 evaluation users.

### Models

| Model | Description |
|---|---|
| **Popularity** | Top-`min_count` items (default 5), excluded if already purchased |
| **Item-item CF** | Binary user x item matrix, cosine similarity, `min_similarity=0.05` |
| **Association Rules** | FP-Growth on invoice baskets; `min_support=0.005`, `min_confidence=0.3`, `min_lift=2.0`, `max_len=3` |
| **Hybrid** | Weighted Borda: `weight_cf=0.6`, `weight_rules=0.4`; falls back to popularity if signal is weak |

### Metrics (averaged over all eval users)

- Recall@10
- Precision@10
- MAP@10
- NDCG@10

### Result on this dataset

CF wins (Recall@10 = 0.0272, MAP@10 = 0.0235). Hybrid is close behind.
Both significantly beat popularity (MAP@10 = 0.0103).

The low absolute numbers reflect the dataset's sparsity - most held-out
items have never been co-purchased with any of the user's past items.

### Cold-start handling

- **New user** (no history): falls back to popularity (via `HybridRecommender`)
- **New item** (never seen in train): ignored (cannot be recommended)

### Outputs

- `artifacts/models/recommender.joblib` (all 4 models + best_name)
- `artifacts/models/recommender_manifest.json`
- `artifacts/reports/recommender_comparison.csv` + `.png`
- `artifacts/reports/recommender_popularity.png`
- `artifacts/reports/recommender_samples.csv` (sample recommendations)

---

## 4. Sales & demand forecasting (Phase 5)

### Targets

Two daily series (374 days):

- `daily_revenue` - sum of `total_price` per day
- `daily_orders` - count of unique `invoice_no` per day

Missing days are filled with 0.

### Validation: rolling-origin

3 folds, each with a 30-day horizon:

| Fold | Train until | Test |
|---|---|---|
| 1 | 2011-09-10 | 2011-09-11 -> 2011-10-10 |
| 2 | 2011-10-10 | 2011-10-11 -> 2011-11-09 |
| 3 | 2011-11-09 | 2011-11-10 -> 2011-12-09 |

Minimum train days = 180.

### Models

| Model | Description |
|---|---|
| **Naive** | Mean of last 7 days |
| **SARIMA** | `SARIMAX(order=(1,1,1), seasonal_order=(1,0,1,7))` |
| **LightGBM** | Recursive multi-step with `lags=[1,7,14,28]`, `rolling=[7,14]`, calendar features |
| **Prophet** | Default additive seasonality |

### Metrics (averaged over folds)

- MAE
- RMSE
- sMAPE

### Result on this dataset

- **daily_revenue**: Prophet wins (MAE = 13,262, sMAPE = 55.4)
- **daily_orders**: SARIMA wins (MAE = 16.2, sMAPE = 45.4)

LightGBM is the weakest - its recursive multi-step strategy accumulates
errors quickly on 30-day horizons. Prophet and SARIMA's explicit
seasonality handle this dataset better.

### Future forecast

Best model per target is **refit on the full 374-day series**, then used
to predict the next 30 days. Output saved to
`artifacts/reports/forecast_future_{target}.csv`.

### Outputs

- `artifacts/models/forecast_daily_revenue.joblib`
- `artifacts/models/forecast_daily_orders.joblib`
- `artifacts/models/forecast_manifest.json`
- `artifacts/reports/forecast_comparison.csv` + `.png`
- `artifacts/reports/forecast_daily_revenue.png` (backtest predictions)
- `artifacts/reports/forecast_daily_orders.png`
- `artifacts/reports/forecast_future_daily_revenue.png`
- `artifacts/reports/forecast_future_daily_orders.png`

---

## 5. Serving layer (Phase 6)

### FastAPI

- Loads models lazily via `@lru_cache` (each model loaded once per process)
- Validates inputs via Pydantic
- Returns 503 if model artifact is missing
- Returns 404 for unknown customer / 400 for invalid input

### Streamlit dashboard

Five tabs:

1. **Overview** - KPIs, monthly revenue, top countries/products
2. **Segments** - cluster sizes, RFM profile, scatter, manifest info
3. **Churn** - model comparison, metrics, feature importance
4. **Recommender** - model comparison, interactive customer selector
5. **Forecast** - model comparison, history + 30-day forecast

### Docker

Single multi-stage image, two containers via docker-compose.

---

## Limitations & honest caveats

1. **Dataset is historical** (2010-2011, UK store). Results reflect that
   context, not any modern e-commerce site.
2. **Small sample sizes per module.** Churn `n_train` ~ 2,785;
   recommender eval users ~ 2,829. Confidence intervals are wide.
3. **Churn label is an assumption**, not ground truth. A different
   definition of "inactive" would produce a different (also valid) model.
4. **Forecast accuracy is moderate.** Daily revenue sMAPE ~ 55% is
   realistic for highly volatile data. The value is in the relative
   ranking and the 20-30% improvement over naive.
5. **No A/B testing.** These are offline evaluations only. Production
   deployment would need online evaluation.
6. **No drift detection or monitoring.** Retraining is manual.
