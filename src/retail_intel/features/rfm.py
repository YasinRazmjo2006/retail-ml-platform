"""RFM (Recency, Frequency, Monetary) feature engineering."""

import numpy as np
import pandas as pd


def compute_rfm(
    df: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute per-customer RFM table."""
    if reference_date is None:
        reference_date = df["invoice_date"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("customer_id")
        .agg(
            recency=("invoice_date", lambda s: (reference_date - s.max()).days),
            frequency=("invoice_no", "nunique"),
            monetary=("total_price", "sum"),
        )
        .reset_index()
    )
    return rfm


def transform_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """Log1p-transform skewed columns (frequency, monetary)."""
    out = rfm.copy()
    out["frequency"] = np.log1p(out["frequency"])
    out["monetary"] = np.log1p(out["monetary"])
    return out
