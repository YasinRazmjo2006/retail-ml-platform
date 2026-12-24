"""Temporal split for recommender evaluation."""
import pandas as pd


def split_leave_one_invoice_out(
    df: pd.DataFrame,
    min_train_items: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out the last invoice per customer (temporally)."""
    work = df.copy()
    work = work.sort_values(["customer_id", "invoice_date", "invoice_no"])

    last_inv = (
        work.groupby("customer_id", as_index=False)["invoice_no"]
        .last()
        .rename(columns={"invoice_no": "_last_invoice"})
    )
    work = work.merge(last_inv, on="customer_id", how="left")
    is_test = work["invoice_no"] == work["_last_invoice"]

    train = work[~is_test].drop(columns=["_last_invoice"]).copy()
    test = work[is_test].drop(columns=["_last_invoice"]).copy()

    train_user_items = (
        train.groupby("customer_id")["stock_code"].apply(set).to_dict()
    )
    test_users = set(test["customer_id"].unique())
    keep = {
        u for u in test_users
        if u in train_user_items and len(train_user_items[u]) >= min_train_items
    }
    test = test[test["customer_id"].isin(keep)].copy()

    return train, test
