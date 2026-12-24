"""FastAPI application for Retail Intelligence."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from retail_intel import __version__
from retail_intel.serving.schemas import (
    ChurnRequest,
    ChurnResponse,
    ForecastResponse,
    HealthResponse,
    ModelsResponse,
    RecommendResponse,
    SegmentRequest,
    SegmentResponse,
)

ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = ROOT / "artifacts" / "reports"
DATA_DIR = ROOT / "data" / "processed"

app = FastAPI(
    title="Retail Intelligence API",
    description="Segmentation, churn, recommendations, and forecasting.",
    version=__version__,
)


@lru_cache(maxsize=1)
def _load_segmentation() -> dict:
    path = MODELS_DIR / "segmentation.joblib"
    if not path.exists():
        raise FileNotFoundError(f'Segmentation model not found: {path}')
    return joblib.load(path)


@lru_cache(maxsize=1)
def _load_churn() -> dict:
    path = MODELS_DIR / "churn.joblib"
    if not path.exists():
        raise FileNotFoundError(f'Churn model not found: {path}')
    return joblib.load(path)


@lru_cache(maxsize=1)
def _load_recommender() -> dict:
    path = MODELS_DIR / "recommender.joblib"
    if not path.exists():
        raise FileNotFoundError(f'Recommender model not found: {path}')
    return joblib.load(path)


@lru_cache(maxsize=1)
def _load_rfm() -> pd.DataFrame:
    path = DATA_DIR / "rfm.parquet"
    if not path.exists():
        raise FileNotFoundError(f'RFM table not found: {path}')
    return pd.read_parquet(path)


@lru_cache(maxsize=1)
def _load_transactions() -> pd.DataFrame:
    path = DATA_DIR / "transactions.parquet"
    if not path.exists():
        raise FileNotFoundError(f'Transactions not found: {path}')
    return pd.read_parquet(path)


def _load_forecast_future(target: str):
    path = REPORTS_DIR / f"forecast_future_{target}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status='ok', version=__version__)


@app.get("/models", response_model=ModelsResponse)
def list_models() -> ModelsResponse:
    available = []
    details = {}
    names = [
        'segmentation', 'churn', 'recommender',
        'forecast_daily_revenue', 'forecast_daily_orders',
    ]
    for name in names:
        if name.startswith('forecast_'):
            target = name.replace('forecast_', '')
            path = REPORTS_DIR / f"forecast_future_{target}.csv"
            manifest = MODELS_DIR / "forecast_manifest.json"
        else:
            path = MODELS_DIR / f"{name}.joblib"
            manifest = MODELS_DIR / f"{name}_manifest.json"
        if path.exists():
            available.append(name)
            info = {'status': 'loaded'}
            if manifest.exists():
                try:
                    info = json.loads(manifest.read_text(encoding='utf-8'))
                except Exception:
                    pass
            details[name] = info
    return ModelsResponse(models=available, details=details)


@app.post("/segment", response_model=SegmentResponse)
def segment(req: SegmentRequest) -> SegmentResponse:
    if req.customer_id is not None:
        try:
            rfm = _load_rfm()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        row = rfm[rfm["customer_id"] == req.customer_id]
        if row.empty:
            raise HTTPException(
                status_code=404,
                detail=f'customer {req.customer_id} not found',
            )
        r = float(row.iloc[0]['recency'])
        f = float(row.iloc[0]['frequency'])
        m = float(row.iloc[0]['monetary'])
    else:
        if req.recency is None or req.frequency is None or req.monetary is None:
            raise HTTPException(
                status_code=400,
                detail='provide either customer_id or (recency, frequency, monetary)',
            )
        r, f, m = req.recency, req.frequency, req.monetary

    try:
        bundle = _load_segmentation()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    x = np.array([[r, np.log1p(f), np.log1p(m)]], dtype=float)
    x_scaled = bundle["scaler"].transform(x)
    cluster = int(bundle["model"].predict(x_scaled)[0])
    labels = bundle.get("labels", {})
    label = labels.get(cluster, labels.get(str(cluster), str(cluster)))
    return SegmentResponse(
        customer_id=req.customer_id, cluster=cluster, business_label=label
    )


@app.post("/churn", response_model=ChurnResponse)
def churn(req: ChurnRequest) -> ChurnResponse:
    try:
        bundle = _load_churn()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    feature_names = bundle["feature_names"]
    x = np.array([[getattr(req, n) for n in feature_names]], dtype=float)
    if bundle["scaler"] is not None:
        x = bundle["scaler"].transform(x)
    proba = float(bundle["model"].predict_proba(x)[0, 1])
    threshold = float(bundle.get("threshold", 0.5))
    return ChurnResponse(
        probability=proba, threshold=threshold, is_churned=proba >= threshold
    )


@app.get("/recommend/{customer_id}", response_model=RecommendResponse)
def recommend(
    customer_id: int, k: int = Query(10, ge=1, le=50)
) -> RecommendResponse:
    try:
        tx = _load_transactions()
        bundle = _load_recommender()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    user_tx = tx[tx["customer_id"] == customer_id]
    if user_tx.empty:
        raise HTTPException(
            status_code=404,
            detail=f'customer {customer_id} not found',
        )
    user_items = user_tx["stock_code"].unique().tolist()
    best_name = bundle["best_name"]
    model = bundle[best_name]
    recs = model.recommend(user_items, k=k)
    return RecommendResponse(
        customer_id=customer_id,
        model_name=best_name,
        recommendations=list(recs),
    )


@app.get("/forecast/{target}", response_model=ForecastResponse)
def forecast(target: str) -> ForecastResponse:
    if target not in ('daily_revenue', 'daily_orders'):
        raise HTTPException(
            status_code=400,
            detail='target must be daily_revenue or daily_orders',
        )
    df = _load_forecast_future(target)
    if df is None:
        raise HTTPException(
            status_code=404, detail=f'forecast for {target} not found'
        )
    dates = [str(d)[:10] for d in df['date'].tolist()]
    values = [float(v) for v in df[target].tolist()]
    return ForecastResponse(target=target, dates=dates, values=values)
