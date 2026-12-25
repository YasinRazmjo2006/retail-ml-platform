"""Run the churn prediction pipeline."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import precision_recall_curve, roc_curve

from retail_intel.features.churn import build_churn_dataset
from retail_intel.models.churn import (
    fit_lightgbm,
    fit_logistic,
    fit_random_forest,
)

ROOT = Path(__file__).resolve().parents[3]
TRANSACTIONS = ROOT / "data" / "processed" / "transactions.parquet"
CONFIG = ROOT / "configs" / "churn.yaml"
MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = ROOT / "artifacts" / "reports"

FEATURE_COLS = [
    "recency",
    "tenure_days",
    "frequency",
    "monetary",
    "n_distinct_products",
    "n_distinct_countries",
    "n_lines",
    "n_invoices",
    "avg_items_per_invoice",
    "avg_days_between",
    "std_days_between",
    "weekend_ratio",
    "n_active_months",
]


def load_config() -> dict:
    with CONFIG.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    horizon = cfg["horizon_days"]
    threshold = cfg.get("threshold", 0.5)
    np.random.seed(seed)

    print("[1/6] Loading transactions...")
    df = pd.read_parquet(TRANSACTIONS)
    print(f"      {len(df):,} rows")

    train_snap = pd.Timestamp(cfg["snapshots"]["train"])
    test_snap = pd.Timestamp(cfg["snapshots"]["test"])

    print(f"[2/6] Building train dataset (snapshot={train_snap.date()})...")
    train = build_churn_dataset(df, train_snap, horizon)
    print(f"      {len(train):,} customers | churn rate={train['churned'].mean():.1%}")

    print(f"[3/6] Building test dataset (snapshot={test_snap.date()})...")
    test = build_churn_dataset(df, test_snap, horizon)
    print(f"      {len(test):,} customers | churn rate={test['churned'].mean():.1%}")

    X_train = train[FEATURE_COLS].values.astype(float)
    y_train = train["churned"].values.astype(int)
    X_test = test[FEATURE_COLS].values.astype(float)
    y_test = test["churned"].values.astype(int)

    print("[4/6] Training models...")
    results = []
    requested = set(cfg.get("models", ["logistic_regression", "random_forest", "lightgbm"]))
    if "logistic_regression" in requested:
        results.append(
            fit_logistic(X_train, y_train, X_test, y_test, FEATURE_COLS, seed, threshold)
        )
    if "random_forest" in requested:
        results.append(
            fit_random_forest(X_train, y_train, X_test, y_test, FEATURE_COLS, seed, threshold)
        )
    if "lightgbm" in requested:
        results.append(
            fit_lightgbm(X_train, y_train, X_test, y_test, FEATURE_COLS, seed, threshold)
        )

    rows = []
    for r in results:
        m = r.metrics
        rows.append(
            {
                "name": r.name,
                "roc_auc": round(m["roc_auc"], 4),
                "pr_auc": round(m["pr_auc"], 4),
                "f1": round(m["f1"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
            }
        )
    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    print()
    print(comparison.to_string(index=False))

    best = max(results, key=lambda r: r.metrics["roc_auc"])
    print(f"\n[5/6] Best model: {best.name} (roc_auc={best.metrics['roc_auc']:.4f})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": best.model,
            "scaler": best.scaler,
            "feature_names": FEATURE_COLS,
            "name": best.name,
            "threshold": threshold,
        },
        MODELS_DIR / "churn.joblib",
    )
    manifest = {
        "phase": "churn",
        "seed": seed,
        "horizon_days": horizon,
        "threshold": threshold,
        "snapshots": {"train": str(train_snap.date()), "test": str(test_snap.date())},
        "n_train": len(train),
        "n_test": len(test),
        "train_churn_rate": float(train["churned"].mean()),
        "test_churn_rate": float(test["churned"].mean()),
        "best_model": best.name,
        "metrics": best.metrics,
        "feature_importance": best.feature_importance,
        "all_models": rows,
        "config": cfg,
    }
    (MODELS_DIR / "churn_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    comparison.to_csv(REPORTS_DIR / "churn_comparison.csv", index=False)

    _plot_roc(results, X_test, y_test, REPORTS_DIR / "churn_roc.png")
    _plot_pr(results, X_test, y_test, REPORTS_DIR / "churn_pr.png")
    _plot_feature_importance(best, REPORTS_DIR / "churn_feature_importance.png")
    _plot_confusion(best, REPORTS_DIR / "churn_confusion.png")

    print("[6/6] Saving artifacts...")
    print(f"  model:  {MODELS_DIR}/churn.joblib")
    print(f"  plots:  {REPORTS_DIR}/churn_*.png")
    print("\nDone.")


def _predict(result, X):
    if result.scaler is not None:
        X = result.scaler.transform(X)
    return result.model.predict_proba(X)[:, 1]


def _plot_roc(results, X_test, y_test, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in results:
        proba = _predict(r, X_test)
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=f"{r.name} (AUC={r.metrics['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_pr(results, X_test, y_test, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in results:
        proba = _predict(r, X_test)
        p, rec, _ = precision_recall_curve(y_test, proba)
        ax.plot(rec, p, label=f"{r.name} (PR-AUC={r.metrics['pr_auc']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_feature_importance(result, path):
    items = sorted(result.feature_importance.items(), key=lambda kv: abs(kv[1]), reverse=True)
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(names[::-1], vals[::-1])
    ax.set_xlabel("importance")
    ax.set_title(f"Feature importance ({result.name})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_confusion(result, path):
    m = result.metrics
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], cmap="Blues")
    for i in range(2):
        for j in range(2):
            val = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]][i][j]
            ax.text(j, i, str(val), ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pred 0", "pred 1"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["true 0", "true 1"])
    ax.set_title(f"Confusion matrix ({result.name})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
