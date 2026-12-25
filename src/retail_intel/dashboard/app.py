"""Streamlit dashboard for Retail Intelligence."""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import contextlib

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = ROOT / "artifacts" / "reports"


def _setup_page() -> None:
    with contextlib.suppress(Exception):
        st.set_page_config(
            page_title="Retail Intelligence",
            page_icon="🛍️",
            layout="wide",
            initial_sidebar_state="collapsed",
        )


@st.cache_data(show_spinner=False)
def load_transactions() -> pd.DataFrame:
    path = DATA_DIR / "transactions.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_rfm() -> pd.DataFrame:
    path = DATA_DIR / "rfm.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_manifest(name: str) -> dict:
    path = MODELS_DIR / f"{name}_manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_bundle(name: str):
    path = MODELS_DIR / f"{name}.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_forecast_future(target: str) -> pd.DataFrame:
    path = REPORTS_DIR / f"forecast_future_{target}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_comparison(name: str) -> pd.DataFrame:
    path = REPORTS_DIR / f"{name}_comparison.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def overview_tab() -> None:
    st.header("Overview")
    tx = load_transactions()
    if tx.empty:
        st.error("transactions.parquet not found. Run prepare_data pipeline.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{tx['customer_id'].nunique():,}")
    c2.metric("Products", f"{tx['stock_code'].nunique():,}")
    c3.metric("Transactions", f"{len(tx):,}")
    c4.metric("Revenue", f"${tx['total_price'].sum():,.0f}")

    c1, c2 = st.columns(2)
    c1.metric(
        "Date range",
        f"{tx['invoice_date'].min().date()} to {tx['invoice_date'].max().date()}",
    )
    c2.metric("Countries", f"{tx['country'].nunique()}")

    st.subheader("Monthly revenue")
    monthly = (
        tx.assign(month=tx["invoice_date"].dt.to_period("M").astype(str))
        .groupby("month")["total_price"]
        .sum()
    )
    st.bar_chart(monthly)

    st.subheader("Top 10 countries by revenue")
    by_country = (
        tx.groupby("country")["total_price"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    st.bar_chart(by_country)

    st.subheader("Top 10 products by revenue")
    top_products = (
        tx.groupby("stock_code")["total_price"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    st.bar_chart(top_products)


def segments_tab() -> None:
    st.header("Customer segments")
    rfm = load_rfm()
    manifest = load_manifest("segmentation")
    if rfm.empty or not manifest:
        st.error("Segmentation artifacts missing. Run run_segmentation pipeline.")
        return

    st.subheader("Cluster sizes")
    sizes = rfm.groupby("business_label")["customer_id"].count().sort_values(ascending=False)
    st.bar_chart(sizes)

    st.subheader("Cluster profiles (mean RFM)")
    profile = (
        rfm.groupby("business_label")[["recency", "frequency", "monetary"]]
        .mean()
        .round(2)
    )
    st.dataframe(profile, width="stretch")

    st.subheader("RFM scatter (recency vs monetary)")
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, group in rfm.groupby("business_label"):
        ax.scatter(group["recency"], group["monetary"], alpha=0.4, s=10, label=label)
    ax.set_xlabel("recency (days)")
    ax.set_ylabel("monetary")
    ax.set_yscale("symlog")
    ax.legend(markerscale=3, frameon=False)
    st.pyplot(fig)

    st.subheader("Model info")
    st.json({
        "final_k": manifest.get("final_k"),
        "silhouette": manifest.get("silhouette"),
        "n_customers": manifest.get("n_customers"),
        "business_labels": manifest.get("business_labels"),
    })


def churn_tab() -> None:
    st.header("Churn prediction")
    manifest = load_manifest("churn")
    if not manifest:
        st.error("Churn artifacts missing. Run run_churn pipeline.")
        return

    st.subheader("Model comparison")
    comparison = load_comparison("churn")
    if not comparison.empty:
        st.dataframe(comparison, width="stretch")

    st.subheader("Best model")
    metrics = manifest.get("metrics", {})
    st.markdown(
        f"**{manifest.get('best_model')}** — "
        f"ROC-AUC = **{metrics.get('roc_auc', 0):.4f}** | "
        f"F1 = **{metrics.get('f1', 0):.4f}** | "
        f"Precision = **{metrics.get('precision', 0):.4f}** | "
        f"Recall = **{metrics.get('recall', 0):.4f}**"
    )

    st.subheader("Churn rates")
    c1, c2 = st.columns(2)
    c1.metric("Train churn rate", f"{manifest.get('train_churn_rate', 0):.1%}")
    c2.metric("Test churn rate", f"{manifest.get('test_churn_rate', 0):.1%}")

    st.subheader("Feature importance (absolute)")
    fi = manifest.get("feature_importance", {})
    if fi:
        fi_sorted = sorted(fi.items(), key=lambda kv: abs(kv[1]), reverse=True)
        names = [k for k, _ in fi_sorted]
        vals = [abs(v) for _, v in fi_sorted]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(names[::-1], vals[::-1])
        ax.set_xlabel("|importance|")
        st.pyplot(fig)


def recommender_tab() -> None:
    st.header("Product recommendations")
    manifest = load_manifest("recommender")
    if not manifest:
        st.error("Recommender artifacts missing. Run run_recommender pipeline.")
        return

    st.subheader("Model comparison")
    comparison = load_comparison("recommender")
    if not comparison.empty:
        st.dataframe(comparison, width="stretch")
    st.markdown(f"Best model: **{manifest.get('best_model')}**")

    st.subheader("Get recommendations for a customer")
    tx = load_transactions()
    if tx.empty:
        return
    sample_customers = (
        tx["customer_id"].drop_duplicates().sort_values().head(50).tolist()
    )
    customer_id = st.selectbox("Customer", sample_customers)
    k = st.slider("Top-k", 1, 20, 10)

    if st.button("Recommend"):
        bundle = load_bundle("recommender")
        if bundle is None:
            st.error("Model not loaded")
            return
        user_items = (
            tx[tx["customer_id"] == customer_id]["stock_code"].unique().tolist()
        )
        best_name = bundle["best_name"]
        model = bundle[best_name]
        recs = model.recommend(user_items, k=k)
        st.write(f"Recommendations from **{best_name}**:")
        st.write(recs)
        st.write("Past purchases (sample):")
        st.write(user_items[:10])


def forecast_tab() -> None:
    st.header("Sales forecast")
    manifest = load_manifest("forecast")
    if not manifest:
        st.error("Forecast artifacts missing. Run run_forecast pipeline.")
        return

    st.subheader("Model comparison")
    comparison = load_comparison("forecast")
    if not comparison.empty:
        st.dataframe(comparison, width="stretch")

    st.subheader("Best models per target")
    st.json(manifest.get("best_models", {}))

    tx = load_transactions()
    if tx.empty:
        return

    st.subheader("Daily revenue: history + 30-day forecast")
    daily_rev = (
        tx.assign(date=tx["invoice_date"].dt.normalize())
        .groupby("date")["total_price"]
        .sum()
    )
    future_rev = load_forecast_future("daily_revenue")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily_rev.index, daily_rev.values, label="history")
    if not future_rev.empty:
        ax.plot(
            pd.to_datetime(future_rev["date"]),
            future_rev["daily_revenue"],
            color="red",
            linewidth=2,
            label="forecast",
        )
    ax.legend()
    st.pyplot(fig)

    st.subheader("Daily orders: history + 30-day forecast")
    daily_orders = (
        tx.assign(date=tx["invoice_date"].dt.normalize())
        .groupby("date")["invoice_no"]
        .nunique()
    )
    future_orders = load_forecast_future("daily_orders")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(daily_orders.index, daily_orders.values, label="history")
    if not future_orders.empty:
        ax.plot(
            pd.to_datetime(future_orders["date"]),
            future_orders["daily_orders"],
            color="red",
            linewidth=2,
            label="forecast",
        )
    ax.legend()
    st.pyplot(fig)


def main() -> None:
    _setup_page()
    st.title("Retail Intelligence Dashboard")
    st.caption("ML-powered analytics for e-commerce")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Overview", "Segments", "Churn", "Recommender", "Forecast"]
    )
    with tab1:
        overview_tab()
    with tab2:
        segments_tab()
    with tab3:
        churn_tab()
    with tab4:
        recommender_tab()
    with tab5:
        forecast_tab()


if __name__ == "__main__":
    main()
