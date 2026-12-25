"""Clean the raw transactions."""

import pandas as pd

# Non-product stock codes (postage, manual, discounts, etc.)
NON_PRODUCT_CODES = {
    "POST",
    "D",
    "M",
    "BANK CHARGES",
    "PAD",
    "DOT",
    "CRUK",
    "C2",
    "S",
    "AMAZONFEE",
    "B",
    "GIFT",
    "ADJUST",
    "ADJUST2",
    "SP1002",
    "TEST001",
    "TEST002",
}


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning rules and add derived columns."""
    df = df.copy()

    # 1. Need a customer for any customer-level analysis
    df = df.dropna(subset=["customer_id"])
    df["customer_id"] = df["customer_id"].astype(int)

    # 2. Drop cancellations and returns
    df = df[~df["invoice_no"].astype(str).str.startswith("C")]
    df = df[df["quantity"] > 0]

    # 3. Drop non-product rows
    df = df[~df["stock_code"].isin(NON_PRODUCT_CODES)]

    # 4. Drop invalid prices
    df = df[df["unit_price"] > 0]

    # 5. Drop rows without a description
    df = df.dropna(subset=["description"])

    # 6. Derived columns
    df["total_price"] = df["quantity"] * df["unit_price"]
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["year"] = df["invoice_date"].dt.year
    df["month"] = df["invoice_date"].dt.month
    df["day"] = df["invoice_date"].dt.day
    df["hour"] = df["invoice_date"].dt.hour
    df["weekday"] = df["invoice_date"].dt.dayofweek
    df["is_weekend"] = df["weekday"] >= 5

    # 7. Remove duplicate rows
    df = df.drop_duplicates()

    return df.reset_index(drop=True)
