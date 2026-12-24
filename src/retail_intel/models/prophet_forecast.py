"""Prophet forecaster (optional dependency)."""
import numpy as np
import pandas as pd


class ProphetForecaster:
    """Wraps Facebook Prophet; raises ImportError if not installed."""

    def __init__(self) -> None:
        self.model_ = None

    def fit(self, daily: pd.DataFrame, target: str) -> "ProphetForecaster":
        from prophet import Prophet

        df = daily[["date", target]].rename(columns={"date": "ds", target: "y"})
        df["ds"] = pd.to_datetime(df["ds"])
        model = Prophet()
        model.fit(df)
        self.model_ = model
        return self

    def predict(self, daily: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
        if self.model_ is None:
            raise RuntimeError("Prophet not fitted")
        future = self.model_.make_future_dataframe(periods=horizon)
        fc = self.model_.predict(future).tail(horizon)
        values = np.maximum(fc["yhat"].values, 0.0)
        return pd.DataFrame(
            {"date": pd.to_datetime(fc["ds"]).values, target: values}
        )
