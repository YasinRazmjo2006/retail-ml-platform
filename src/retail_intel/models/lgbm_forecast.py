"""LightGBM forecaster with recursive multi-step prediction."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from retail_intel.features.time_series import (
    build_ts_features,
    feature_columns,
)


class LightGBMForecaster:
    """Supervised forecaster using lag/rolling/calendar features."""

    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        max_depth: int = 4,
        num_leaves: int = 15,
        min_child_samples: int = 10,
        lags: list[int] | None = None,
        rolling_windows: list[int] | None = None,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.lags = lags or [1, 7, 14, 28]
        self.rolling_windows = rolling_windows or [7, 14]
        self.seed = seed
        self.model_ = None
        self._cols: list[str] = []

    def fit(self, daily: pd.DataFrame, target: str) -> "LightGBMForecaster":
        feats = build_ts_features(
            daily, target, self.lags, self.rolling_windows
        )
        feats = feats.dropna(subset=[target]).reset_index(drop=True)
        self._cols = feature_columns(self.lags, self.rolling_windows)
        usable = feats.dropna(subset=self._cols)
        X = usable[self._cols]
        y = usable[target]
        self.model_ = LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            num_leaves=self.num_leaves,
            min_child_samples=self.min_child_samples,
            random_state=self.seed,
            verbose=-1,
        )
        self.model_.fit(X, y)
        return self

    def predict(
        self, daily: pd.DataFrame, target: str, horizon: int
    ) -> pd.DataFrame:
        if self.model_ is None:
            raise RuntimeError("LightGBM not fitted")
        history = daily[["date", target]].copy().reset_index(drop=True)
        for _ in range(horizon):
            feats = build_ts_features(
                history, target, self.lags, self.rolling_windows
            )
            last = feats.iloc[[-1]]
            X = last[self._cols]
            y_hat = float(self.model_.predict(X)[0])
            y_hat = max(y_hat, 0.0)
            next_date = pd.to_datetime(history["date"]).max() + pd.Timedelta(days=1)
            history = pd.concat(
                [
                    history,
                    pd.DataFrame({"date": [next_date], target: [y_hat]}),
                ],
                ignore_index=True,
            )
        return history.iloc[-horizon:][["date", target]].reset_index(drop=True)
