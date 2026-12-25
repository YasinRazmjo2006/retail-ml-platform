"""Tests for temporal split."""

import pandas as pd

from retail_intel.features.recommender import split_leave_one_invoice_out


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 1, 1, 2, 2, 3],
            "invoice_no": ["I1", "I1", "I2", "I2", "I3", "I4", "I5"],
            "stock_code": ["A", "B", "C", "D", "X", "Y", "Z"],
            "invoice_date": pd.to_datetime(
                [
                    "2011-01-01",
                    "2011-01-01",
                    "2011-02-01",
                    "2011-02-01",
                    "2011-01-01",
                    "2011-02-01",
                    "2011-01-01",
                ]
            ),
        }
    )


def test_split_keeps_users_with_multiple_invoices():
    _train, test = split_leave_one_invoice_out(make_df())
    assert set(test["customer_id"].unique()) == {1, 2}


def test_split_holds_out_last_invoice():
    train, test = split_leave_one_invoice_out(make_df())
    c1_test = set(test[test["customer_id"] == 1]["stock_code"])
    c1_train = set(train[train["customer_id"] == 1]["stock_code"])
    assert c1_test == {"C", "D"}
    assert c1_train == {"A", "B"}


def test_split_drops_single_invoice_users():
    train, test = split_leave_one_invoice_out(make_df())
    assert 3 not in test["customer_id"].values
    assert 3 not in train["customer_id"].values


def test_split_min_train_items_filter():
    _train, test = split_leave_one_invoice_out(make_df(), min_train_items=2)
    # customer 2 has only X in train (1 item), filtered out
    assert set(test["customer_id"].unique()) == {1}
