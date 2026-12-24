"""Tests for LightGBMForecaster."""
import numpy as np
import pandas as pd

from retail_intel.models.lgbm_forecast import LightGBMForecaster


def make_series(n: int = 90) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    y = 100.0 + 5.0 * np.sin(np.arange(n) / 7.0) + rng.normal(0, 2, n)
    return pd.DataFrame({
        "date": pd.date_range("2011-01-01", periods=n, freq="D"),
        "y": y,
    })


def test_lgbm_fit_predict_shape():
    daily = make_series()
    model = LightGBMForecaster(
        n_estimators=50, lags=[1, 7], rolling_windows=[7]
    )
    model.fit(daily, "y")
    pred = model.predict(daily, "y", horizon=5)
    assert len(pred) == 5
    assert list(pred.columns) == ["date", "y"]


def test_lgbm_predictions_finite_and_nonnegative():
    daily = make_series()
    model = LightGBMForecaster(
        n_estimators=50, lags=[1, 7], rolling_windows=[7]
    )
    model.fit(daily, "y")
    pred = model.predict(daily, "y", horizon=7)
    assert np.isfinite(pred["y"]).all()
    assert (pred["y"] >= 0).all()


def test_lgbm_dates_continue():
    daily = make_series()
    model = LightGBMForecaster(
        n_estimators=50, lags=[1, 7], rolling_windows=[7]
    )
    model.fit(daily, "y")
    pred = model.predict(daily, "y", horizon=3)
    last_date = daily["date"].max()
    assert pred["date"].iloc[0] == last_date + pd.Timedelta(days=1)


def test_lgbm_unfitted_raises():
    daily = make_series()
    model = LightGBMForecaster()
    try:
        model.predict(daily, "y", horizon=3)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
