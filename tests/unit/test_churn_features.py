"""Tests for churn feature engineering."""

import pandas as pd

from retail_intel.features.churn import (
    build_churn_dataset,
    compute_churn_features,
)


def make_tx() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 1, 2, 2, 2, 3, 4],
            "invoice_no": ["A", "A", "B", "C", "D", "G", "E", "F"],
            "stock_code": ["P1", "P2", "P1", "P1", "P3", "P1", "P1", "P2"],
            "country": ["UK"] * 8,
            "quantity": [1, 1, 2, 1, 1, 1, 1, 1],
            "unit_price": [10.0, 5.0, 10.0, 20.0, 30.0, 100.0, 40.0, 50.0],
            "total_price": [10.0, 5.0, 20.0, 20.0, 30.0, 100.0, 40.0, 50.0],
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-01",
                    "2011-02-01",
                    "2011-03-01",
                    "2011-04-01",
                    "2011-06-01",
                    "2011-06-01",
                    "2011-07-01",
                ]
            ),
            "is_weekend": [False, False, False, False, False, False, True, False],
        }
    )


def test_features_basic():
    df = make_tx()
    snap = pd.Timestamp("2011-05-01")
    feats = compute_churn_features(df, snap)
    assert set(feats["customer_id"]) == {1, 2}
    row1 = feats.set_index("customer_id").loc[1]
    assert row1["frequency"] == 2
    assert row1["monetary"] == 35.0
    assert row1["n_distinct_products"] == 2
    assert row1["n_invoices"] == 2
    assert row1["n_lines"] == 3
    assert row1["avg_items_per_invoice"] == 1.5
    assert row1["avg_days_between"] == 31.0
    assert row1["std_days_between"] == 0.0
    assert row1["tenure_days"] == 120
    assert row1["recency"] == 89


def test_label_churned_when_no_future_purchase():
    df = make_tx()
    snap = pd.Timestamp("2011-05-01")
    ds = build_churn_dataset(df, snap, horizon_days=90)
    row1 = ds.set_index("customer_id").loc[1]
    row2 = ds.set_index("customer_id").loc[2]
    assert row1["churned"] == 1  # customer 1 never buys after May 1
    assert row2["churned"] == 0  # customer 2 buys June 1 (within 90d)


def test_label_window_respects_horizon():
    df = make_tx()
    snap = pd.Timestamp("2011-05-01")
    ds = build_churn_dataset(df, snap, horizon_days=30)
    row2 = ds.set_index("customer_id").loc[2]
    assert row2["churned"] == 1  # June 1 is > 30d after May 1


def test_customers_without_obs_are_absent():
    df = make_tx()
    snap = pd.Timestamp("2011-05-01")
    feats = compute_churn_features(df, snap)
    # customers 3 and 4 only have future purchases
    assert 3 not in set(feats["customer_id"])
    assert 4 not in set(feats["customer_id"])


def test_empty_observation_returns_empty():
    df = make_tx()
    snap = pd.Timestamp("2010-01-01")
    feats = compute_churn_features(df, snap)
    assert feats.empty
