"""Naive forecasters (baselines)."""
import pandas as pd


class NaiveForecaster:
    """Predict the mean of the last `window` values for all future days."""

    def __init__(self, window: int = 7) -> None:
        self.window = window
        self._value: float = 0.0

    def fit(self, daily: pd.DataFrame, target: str) -> "NaiveForecaster":
        tail = daily[target].astype(float).tail(self.window)
        self._value = float(tail.mean()) if len(tail) else 0.0
        return self

    def predict(self, daily: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
        last_date = pd.to_datetime(daily["date"]).max()
        dates = pd.date_range(
            last_date + pd.Timedelta(days=1), periods=horizon, freq="D"
        )
        return pd.DataFrame({"date": dates, target: [self._value] * horizon})
