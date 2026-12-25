"""Tests for RFM feature builder."""

import numpy as np
import pandas as pd

from retail_intel.features.rfm import compute_rfm, transform_rfm


def make_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 1, 2, 2, 3],
            "invoice_no": ["A", "A", "B", "C", "D", "E"],
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-01",
                    "2011-02-01",
                    "2011-03-01",
                    "2011-04-01",
                    "2011-06-01",
                ]
            ),
            "total_price": [10.0, 5.0, 20.0, 100.0, 50.0, 30.0],
        }
    )


def test_compute_rfm_columns():
    rfm = compute_rfm(make_transactions())
    assert set(rfm.columns) == {"customer_id", "recency", "frequency", "monetary"}


def test_compute_rfm_values():
    rfm = compute_rfm(make_transactions(), reference_date=pd.Timestamp("2011-07-01"))
    rfm = rfm.set_index("customer_id")
    assert rfm.loc[1, "recency"] == 150
    assert rfm.loc[1, "frequency"] == 2
    assert rfm.loc[1, "monetary"] == 35.0
    assert rfm.loc[2, "frequency"] == 2
    assert rfm.loc[2, "monetary"] == 150.0
    assert rfm.loc[3, "frequency"] == 1
    assert rfm.loc[3, "monetary"] == 30.0


def test_compute_rfm_default_reference():
    rfm = compute_rfm(make_transactions())
    assert rfm.set_index("customer_id").loc[3, "recency"] == 1


def test_transform_rfm_applies_log():
    rfm_agg = compute_rfm(make_transactions())
    transformed = transform_rfm(rfm_agg)
    row3 = transformed.set_index("customer_id").loc[3]
    assert np.isclose(row3["frequency"], np.log1p(1))
    row1 = transformed.set_index("customer_id").loc[1]
    assert np.isclose(row1["frequency"], np.log1p(2))
