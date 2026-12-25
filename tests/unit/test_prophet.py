"""Tests for ProphetForecaster (skips if prophet not available)."""

import importlib.util

import numpy as np
import pandas as pd
import pytest

from retail_intel.models.prophet_forecast import ProphetForecaster

PROPHET_AVAILABLE = importlib.util.find_spec("prophet") is not None


@pytest.mark.skipif(not PROPHET_AVAILABLE, reason="prophet not installed")
def test_prophet_fit_predict_shape():
    n = 60
    daily = pd.DataFrame(
        {
            "date": pd.date_range("2011-01-01", periods=n, freq="D"),
            "y": 100.0 + 5.0 * np.sin(np.arange(n) / 7.0),
        }
    )
    model = ProphetForecaster()
    model.fit(daily, "y")
    pred = model.predict(daily, "y", horizon=5)
    assert len(pred) == 5
    assert list(pred.columns) == ["date", "y"]
    assert np.isfinite(pred["y"]).all()
