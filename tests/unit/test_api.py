"""Tests for FastAPI endpoints."""

import pytest
from fastapi.testclient import TestClient

from retail_intel.serving.api import MODELS_DIR, REPORTS_DIR, app

client = TestClient(app)

HAS_SEGMENT = (MODELS_DIR / "segmentation.joblib").exists()
HAS_CHURN = (MODELS_DIR / "churn.joblib").exists()
HAS_RECOMMENDER = (MODELS_DIR / "recommender.joblib").exists()
HAS_FORECAST = (REPORTS_DIR / "forecast_future_daily_revenue.csv").exists()


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_models_endpoint():
    r = client.get("/models")
    assert r.status_code == 200
    body = r.json()
    assert "models" in body
    assert isinstance(body["models"], list)


@pytest.mark.skipif(not HAS_SEGMENT, reason="segmentation artifact missing")
def test_segment_with_customer_id():
    r = client.post("/segment", json={"customer_id": 17850})
    assert r.status_code == 200
    body = r.json()
    assert "cluster" in body
    assert "business_label" in body
    assert isinstance(body["cluster"], int)


@pytest.mark.skipif(not HAS_SEGMENT, reason="segmentation artifact missing")
def test_segment_with_rfm():
    r = client.post(
        "/segment",
        json={"recency": 10, "frequency": 5, "monetary": 1000},
    )
    assert r.status_code == 200
    body = r.json()
    assert "cluster" in body


def test_segment_missing_input():
    r = client.post("/segment", json={})
    assert r.status_code == 400


@pytest.mark.skipif(not HAS_SEGMENT, reason="segmentation artifact missing")
def test_segment_unknown_customer():
    r = client.post("/segment", json={"customer_id": 999999999})
    assert r.status_code == 404


@pytest.mark.skipif(not HAS_CHURN, reason="churn artifact missing")
def test_churn_endpoint():
    payload = {
        "recency": 30,
        "tenure_days": 200,
        "frequency": 5,
        "monetary": 500,
        "n_distinct_products": 20,
        "n_distinct_countries": 1,
        "n_lines": 30,
        "n_invoices": 5,
        "avg_items_per_invoice": 6,
        "avg_days_between": 30,
        "std_days_between": 10,
        "weekend_ratio": 0.1,
        "n_active_months": 5,
    }
    r = client.post("/churn", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["is_churned"], bool)


@pytest.mark.skipif(not HAS_RECOMMENDER, reason="recommender artifact missing")
def test_recommend_endpoint():
    r = client.get("/recommend/17850?k=5")
    assert r.status_code == 200
    body = r.json()
    assert body["customer_id"] == 17850
    assert isinstance(body["recommendations"], list)
    assert len(body["recommendations"]) <= 5


def test_recommend_unknown_customer():
    r = client.get("/recommend/999999999")
    assert r.status_code in (404, 503)


@pytest.mark.skipif(not HAS_FORECAST, reason="forecast artifacts missing")
def test_forecast_endpoint():
    r = client.get("/forecast/daily_revenue")
    assert r.status_code == 200
    body = r.json()
    assert body["target"] == "daily_revenue"
    assert len(body["dates"]) == 30
    assert len(body["values"]) == 30


def test_forecast_invalid_target():
    r = client.get("/forecast/invalid_target")
    assert r.status_code == 400
