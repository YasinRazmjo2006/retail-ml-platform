"""Time-series aggregation, folds, and feature engineering."""
import numpy as np
import pandas as pd


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate transactions to daily store-wide metrics."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["invoice_date"]).dt.normalize()
    daily = (
        df.groupby("date")
        .agg(
            daily_revenue=("total_price", "sum"),
            daily_orders=("invoice_no", "nunique"),
            daily_customers=("customer_id", "nunique"),
        )
        .reset_index()
        .sort_values("date")
    )
    full_range = pd.date_range(
        daily["date"].min(), daily["date"].max(), freq="D"
    )
    daily = (
        daily.set_index("date")
        .reindex(full_range)
        .rename_axis("date")
        .reset_index()
    )
    for col in ["daily_revenue", "daily_orders", "daily_customers"]:
        daily[col] = daily[col].fillna(0.0)
    return daily


def make_folds(
    dates: pd.Series,
    horizon: int = 30,
    n_folds: int = 3,
    min_train_days: int = 180,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Rolling-origin folds: each fold is (train_end, test_start, test_end)."""
    dates = pd.to_datetime(pd.Series(dates)).sort_values().reset_index(drop=True)
    n = len(dates)
    folds = []
    for i in range(n_folds):
        test_end_idx = n - (n_folds - 1 - i) * horizon
        test_start_idx = test_end_idx - horizon
        if test_start_idx < min_train_days:
            continue
        train_end = dates.iloc[test_start_idx - 1]
        test_start = dates.iloc[test_start_idx]
        test_end = dates.iloc[test_end_idx - 1]
        folds.append((train_end, test_start, test_end))
    return folds


def build_ts_features(
    daily: pd.DataFrame,
    target: str,
    lags: list[int],
    rolling_windows: list[int],
) -> pd.DataFrame:
    """Add lag, rolling, and calendar features for a univariate target."""
    df = daily.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    for lag in lags:
        df[f"lag_{lag}"] = df[target].shift(lag)

    for w in rolling_windows:
        df[f"roll_mean_{w}"] = df[target].shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = df[target].shift(1).rolling(w).std()

    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_month"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["trend"] = (df["date"] - df["date"].min()).dt.days

    return df


def feature_columns(lags: list[int], rolling_windows: list[int]) -> list[str]:
    cols = [f"lag_{l}" for l in lags]
    cols += [f"roll_mean_{w}" for w in rolling_windows]
    cols += [f"roll_std_{w}" for w in rolling_windows]
    cols += ["day_of_week", "day_of_month", "month", "is_weekend", "trend"]
    return cols
