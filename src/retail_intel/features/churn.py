"""Churn feature engineering and label construction."""

import numpy as np
import pandas as pd


def compute_churn_features(
    df: pd.DataFrame,
    snapshot_date: pd.Timestamp,
) -> pd.DataFrame:
    """Per-customer features from data <= snapshot_date."""
    obs = df[df["invoice_date"] <= snapshot_date].copy()
    if obs.empty:
        return pd.DataFrame()

    g = obs.groupby("customer_id")

    invoice_dates = g["invoice_date"].agg(lambda s: sorted(s.unique()))

    def _avg_gap(dates):
        if len(dates) < 2:
            return 0.0
        diffs = np.diff(dates).astype("timedelta64[D]").astype(int)
        return float(np.mean(diffs))

    def _std_gap(dates):
        if len(dates) < 2:
            return 0.0
        diffs = np.diff(dates).astype("timedelta64[D]").astype(int)
        return float(np.std(diffs))

    feats = pd.DataFrame(
        {
            "recency": (snapshot_date - g["invoice_date"].max()).dt.days.astype(int),
            "tenure_days": (snapshot_date - g["invoice_date"].min()).dt.days.astype(int),
            "frequency": g["invoice_no"].nunique(),
            "monetary": g["total_price"].sum(),
            "n_distinct_products": g["stock_code"].nunique(),
            "n_distinct_countries": g["country"].nunique(),
            "n_lines": g.size(),
            "n_invoices": g["invoice_no"].nunique(),
            "avg_items_per_invoice": g.size() / g["invoice_no"].nunique(),
            "avg_days_between": invoice_dates.apply(_avg_gap),
            "std_days_between": invoice_dates.apply(_std_gap),
            "weekend_ratio": g["is_weekend"].mean(),
        }
    ).reset_index()

    months = obs.assign(_m=obs["invoice_date"].dt.to_period("M"))
    n_months = months.groupby("customer_id")["_m"].nunique().rename("n_active_months")
    feats = feats.merge(n_months, on="customer_id", how="left")
    feats["n_active_months"] = feats["n_active_months"].fillna(0).astype(int)

    feats["avg_days_between"] = feats["avg_days_between"].fillna(0)
    feats["std_days_between"] = feats["std_days_between"].fillna(0)

    return feats


def build_churn_dataset(
    df: pd.DataFrame,
    snapshot_date: pd.Timestamp,
    horizon_days: int = 90,
) -> pd.DataFrame:
    """Features + label `churned` at snapshot_date."""
    feats = compute_churn_features(df, snapshot_date)
    if feats.empty:
        return feats

    horizon_end = snapshot_date + pd.Timedelta(days=horizon_days)
    label_window = df[(df["invoice_date"] > snapshot_date) & (df["invoice_date"] <= horizon_end)]
    active_future = set(label_window["customer_id"].unique())
    feats["churned"] = (~feats["customer_id"].isin(active_future)).astype(int)
    return feats
