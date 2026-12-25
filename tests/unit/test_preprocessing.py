"""Tests for preprocessing.clean."""

import pandas as pd

from retail_intel.data.preprocessing import clean


def make_sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "invoice_no": ["536365", "536365", "C536379", "536365", "536365", "536365"],
            "stock_code": ["85123A", "71053", "D", "85123A", "POST", "22423"],
            "description": [
                "WHITE HANGING",
                "WHITE METAL",
                "Discount",
                "WHITE HANGING",
                "POSTAGE",
                "REGENCY",
            ],
            "quantity": [6, 6, -1, 6, 1, 1],
            "invoice_date": pd.to_datetime(["2010-12-01 08:26"] * 6),
            "unit_price": [2.55, 3.39, 18.0, 2.55, 18.0, 4.95],
            "customer_id": [17850.0] * 6,
            "country": ["United Kingdom"] * 6,
        }
    )


def test_removes_cancellations() -> None:
    out = clean(make_sample())
    assert out["invoice_no"].astype(str).str.startswith("C").sum() == 0
    assert (out["quantity"] > 0).all()


def test_removes_non_products() -> None:
    out = clean(make_sample())
    assert "D" not in out["stock_code"].values
    assert "POST" not in out["stock_code"].values


def test_adds_total_price() -> None:
    out = clean(make_sample())
    assert "total_price" in out.columns
    for _, row in out.iterrows():
        assert abs(row["total_price"] - row["quantity"] * row["unit_price"]) < 1e-9


def test_drops_missing_customer() -> None:
    df = make_sample()
    df.loc[0, "customer_id"] = None
    out = clean(df)
    assert out["customer_id"].isna().sum() == 0


def test_adds_date_parts() -> None:
    out = clean(make_sample())
    for col in ["year", "month", "day", "hour", "weekday", "is_weekend"]:
        assert col in out.columns
