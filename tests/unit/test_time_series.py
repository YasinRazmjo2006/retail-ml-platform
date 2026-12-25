"""Tests for time-series aggregation and folds."""

import pandas as pd

from retail_intel.features.time_series import (
    aggregate_daily,
    build_ts_features,
    feature_columns,
    make_folds,
)


def make_tx() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "invoice_no": ["I1", "I1", "I2", "I3"],
            "customer_id": [1, 1, 2, 1],
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01 10:00",
                    "2011-01-01 11:00",
                    "2011-01-01 12:00",
                    "2011-01-03 10:00",
                ]
            ),
            "total_price": [10.0, 5.0, 20.0, 30.0],
        }
    )


def test_aggregate_daily_sums():
    daily = aggregate_daily(make_tx())
    d1 = daily[daily["date"] == pd.Timestamp("2011-01-01")].iloc[0]
    assert d1["daily_revenue"] == 35.0
    assert d1["daily_orders"] == 2
    assert d1["daily_customers"] == 2


def test_aggregate_daily_fills_missing():
    daily = aggregate_daily(make_tx())
    assert len(daily) == 3
    d2 = daily[daily["date"] == pd.Timestamp("2011-01-02")].iloc[0]
    assert d2["daily_revenue"] == 0.0


def test_make_folds_shape():
    dates = pd.date_range("2011-01-01", periods=200, freq="D")
    folds = make_folds(dates, horizon=30, n_folds=3, min_train_days=100)
    assert len(folds) == 3


def test_make_folds_non_overlapping_tests():
    dates = pd.date_range("2011-01-01", periods=200, freq="D")
    folds = make_folds(dates, horizon=30, n_folds=3, min_train_days=100)
    test_starts = [f[1] for f in folds]
    test_ends = [f[2] for f in folds]
    for i in range(len(folds) - 1):
        assert test_ends[i] < test_starts[i + 1]


def test_make_folds_respects_min_train():
    dates = pd.date_range("2011-01-01", periods=100, freq="D")
    folds = make_folds(dates, horizon=30, n_folds=3, min_train_days=80)
    assert len(folds) == 0


def test_build_ts_features_lags():
    dates = pd.date_range("2011-01-01", periods=50, freq="D")
    daily = pd.DataFrame(
        {
            "date": dates,
            "daily_revenue": [float(i + 1) for i in range(50)],
        }
    )
    feats = build_ts_features(daily, "daily_revenue", lags=[1, 7], rolling_windows=[7])
    assert "lag_1" in feats.columns
    assert "roll_mean_7" in feats.columns
    assert feats["lag_1"].iloc[10] == feats["daily_revenue"].iloc[9]


def test_build_ts_features_has_calendar():
    dates = pd.date_range("2011-01-01", periods=50, freq="D")
    daily = pd.DataFrame(
        {
            "date": dates,
            "daily_revenue": [float(i + 1) for i in range(50)],
        }
    )
    feats = build_ts_features(daily, "daily_revenue", lags=[1], rolling_windows=[7])
    for col in ["day_of_week", "day_of_month", "month", "is_weekend", "trend"]:
        assert col in feats.columns


def test_feature_columns_list():
    cols = feature_columns([1, 7], [7, 14])
    assert "lag_1" in cols
    assert "lag_7" in cols
    assert "roll_mean_7" in cols
    assert "roll_std_14" in cols
    assert "trend" in cols
