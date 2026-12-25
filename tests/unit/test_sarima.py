"""Tests for SARIMAForecaster (small, fast config)."""

import numpy as np
import pandas as pd

from retail_intel.models.sarima import SARIMAForecaster


def make_series(n: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2011-01-01", periods=n, freq="D"),
            "y": 100.0 + 5.0 * np.sin(np.arange(n) / 7.0),
        }
    )


def test_sarima_fit_predict_shape():
    daily = make_series()
    model = SARIMAForecaster(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0))
    model.fit(daily, "y")
    pred = model.predict(daily, "y", horizon=5)
    assert len(pred) == 5
    assert list(pred.columns) == ["date", "y"]


def test_sarima_predictions_finite_and_nonnegative():
    daily = make_series()
    model = SARIMAForecaster(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0))
    model.fit(daily, "y")
    pred = model.predict(daily, "y", horizon=5)
    assert np.isfinite(pred["y"]).all()
    assert (pred["y"] >= 0).all()


def test_sarima_dates_continue():
    daily = make_series()
    model = SARIMAForecaster(order=(1, 0, 0), seasonal_order=(0, 0, 0, 0))
    model.fit(daily, "y")
    pred = model.predict(daily, "y", horizon=3)
    last_date = daily["date"].max()
    assert pred["date"].iloc[0] == last_date + pd.Timedelta(days=1)


def test_sarima_unfitted_raises():
    daily = make_series()
    model = SARIMAForecaster()
    try:
        model.predict(daily, "y", horizon=3)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
