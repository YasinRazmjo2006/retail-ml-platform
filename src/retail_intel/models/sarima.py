"""SARIMA forecaster (statsmodels)."""
import numpy as np
import pandas as pd


class SARIMAForecaster:
    """Wraps statsmodels SARIMAX."""

    def __init__(
        self,
        order: tuple = (1, 1, 1),
        seasonal_order: tuple = (1, 0, 1, 7),
    ) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self._fit = None

    def fit(self, daily: pd.DataFrame, target: str) -> "SARIMAForecaster":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = daily[target].astype(float).values
        model = SARIMAX(
            y,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self._fit = model.fit(disp=False)
        return self

    def predict(self, daily: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
        if self._fit is None:
            raise RuntimeError("SARIMA not fitted")
        fc = np.asarray(self._fit.forecast(steps=horizon), dtype=float)
        fc = np.where(np.isfinite(fc), fc, 0.0)
        fc = np.maximum(fc, 0.0)
        last_date = pd.to_datetime(daily["date"]).max()
        dates = pd.date_range(
            last_date + pd.Timedelta(days=1), periods=horizon, freq="D"
        )
        return pd.DataFrame({"date": dates, target: fc})
