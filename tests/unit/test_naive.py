"""Tests for NaiveForecaster."""

import pandas as pd

from retail_intel.models.naive import NaiveForecaster


def make_daily(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2011-01-01", periods=n, freq="D"),
            "y": [float(i + 1) for i in range(n)],
        }
    )


def test_naive_fit_mean():
    model = NaiveForecaster(window=7).fit(make_daily(), "y")
    # last 7 values are 24..30, mean = 27
    assert abs(model._value - 27.0) < 1e-9


def test_naive_predict_shape():
    model = NaiveForecaster(window=7).fit(make_daily(), "y")
    pred = model.predict(make_daily(), "y", horizon=5)
    assert len(pred) == 5
    assert list(pred.columns) == ["date", "y"]


def test_naive_predict_constant():
    model = NaiveForecaster(window=7).fit(make_daily(), "y")
    pred = model.predict(make_daily(), "y", horizon=3)
    assert pred["y"].nunique() == 1


def test_naive_predict_dates_continue():
    daily = make_daily()
    model = NaiveForecaster().fit(daily, "y")
    pred = model.predict(daily, "y", horizon=3)
    last_date = daily["date"].max()
    assert pred["date"].iloc[0] == last_date + pd.Timedelta(days=1)
    assert pred["date"].iloc[-1] == last_date + pd.Timedelta(days=3)
