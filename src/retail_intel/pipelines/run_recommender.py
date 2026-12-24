"""Run the product recommendation pipeline."""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from retail_intel.evaluation.recommender import evaluate_recommender
from retail_intel.features.recommender import split_leave_one_invoice_out
from retail_intel.models.cf import ItemItemCF
from retail_intel.models.hybrid import HybridRecommender
from retail_intel.models.popularity import PopularityRecommender
from retail_intel.models.rules import AssociationRulesRecommender

ROOT = Path(__file__).resolve().parents[3]
TRANSACTIONS = ROOT / "data" / "processed" / "transactions.parquet"
CONFIG = ROOT / "configs" / "recommender.yaml"
MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = ROOT / "artifacts" / "reports"


def load_config() -> dict:
    with CONFIG.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    top_k = cfg["top_k"]
    eval_k = cfg["evaluation"]["k"]
    np.random.seed(seed)

    print("[1/7] Loading transactions...")
    df = pd.read_parquet(TRANSACTIONS)
    print(
        f"      {len(df):,} rows | "
        f"{df['customer_id'].nunique():,} customers | "
        f"{df['stock_code'].nunique():,} products"
    )

    print("[2/7] Temporal split (leave-one-invoice-out)...")
    train, test = split_leave_one_invoice_out(
        df, min_train_items=cfg["evaluation"]["min_train_items"]
    )
    print(f"      train: {len(train):,} rows")
    print(f"      test : {len(test):,} rows")

    test_user_items = (
        test.groupby("customer_id")["stock_code"].apply(set).to_dict()
    )
    train_user_items = (
        train.groupby("customer_id")["stock_code"].apply(set).to_dict()
    )
    print(f"      eval users: {len(test_user_items):,}")

    print("[3/7] Fitting popularity...")
    popularity = PopularityRecommender(
        min_count=cfg["popularity"]["min_count"]
    ).fit(train)
    print(f"      top items: {len(popularity.top_items):,}")

    print("[4/7] Fitting item-item CF...")
    t0 = time.time()
    cf = ItemItemCF(min_similarity=cfg["cf"]["min_similarity"]).fit(train)
    nnz = cf.similarity.nnz
    total = cf.similarity.shape[0] * cf.similarity.shape[1]
    density = nnz / total if total else 0.0
    print(f"      shape={cf.similarity.shape} nnz={nnz:,} density={density:.2%}")
    print(f"      done in {time.time() - t0:.1f}s")

    print("[5/7] Fitting association rules...")
    t0 = time.time()
    rules = AssociationRulesRecommender(
        min_support=cfg["rules"]["min_support"],
        min_confidence=cfg["rules"]["min_confidence"],
        min_lift=cfg["rules"]["min_lift"],
        max_len=cfg["rules"]["max_len"],
    ).fit(train)
    print(f"      rules: {rules.n_rules:,}")
    print(f"      done in {time.time() - t0:.1f}s")

    print("[6/7] Building hybrid...")
    hybrid = HybridRecommender(
        popularity=popularity,
        cf=cf,
        rules=rules,
        weight_cf=cfg["hybrid"]["weight_cf"],
        weight_rules=cfg["hybrid"]["weight_rules"],
        candidate_pool=cfg["hybrid"]["candidate_pool"],
    )

    print(f"[7/7] Evaluating (k={eval_k})...")
    models = {
        "popularity": popularity,
        "cf": cf,
        "rules": rules,
        "hybrid": hybrid,
    }
    rows = []
    for name, model in models.items():
        t0 = time.time()
        metrics = evaluate_recommender(
            model, test_user_items, train_user_items, k=eval_k
        )
        metrics["name"] = name
        rows.append(metrics)
        print(f"      {name:<12} done in {time.time() - t0:.1f}s")

    comparison = pd.DataFrame(rows)
    cols = ["name", "recall@k", "precision@k", "map@k", "ndcg@k", "n_users"]
    comparison = (
        comparison[cols].sort_values("map@k", ascending=False).reset_index(drop=True)
    )
    print()
    print(comparison.to_string(index=False))

    best_name = str(comparison.iloc[0]["name"])
    best_model = models[best_name]
    print(f"\nBest model: {best_name}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "popularity": popularity,
            "cf": cf,
            "rules": rules,
            "hybrid": hybrid,
            "best_name": best_name,
        },
        MODELS_DIR / "recommender.joblib",
        compress=3,
    )
    print(f"  Saved: {MODELS_DIR / 'recommender.joblib'}")

    manifest = {
        "phase": "recommender",
        "seed": seed,
        "top_k": top_k,
        "eval_k": eval_k,
        "n_train_rows": int(len(train)),
        "n_test_rows": int(len(test)),
        "n_eval_users": int(len(test_user_items)),
        "best_model": best_name,
        "comparison": comparison.to_dict(orient="records"),
        "config": cfg,
    }
    (MODELS_DIR / "recommender_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    comparison.to_csv(REPORTS_DIR / "recommender_comparison.csv", index=False)
    _plot_comparison(comparison, REPORTS_DIR / "recommender_comparison.png")
    _plot_popularity(popularity, REPORTS_DIR / "recommender_popularity.png")
    _save_samples(
        best_model,
        test_user_items,
        train_user_items,
        top_k,
        REPORTS_DIR / "recommender_samples.csv",
    )

    print("\nDone.")
    print(f"  model:    {MODELS_DIR}/recommender.joblib")
    print(f"  reports:  {REPORTS_DIR}/recommender_*")


def _plot_comparison(comparison: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(comparison))
    width = 0.2
    metrics = ["recall@k", "precision@k", "map@k", "ndcg@k"]
    for i, m in enumerate(metrics):
        ax.bar(x + i * width, comparison[m], width, label=m)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(comparison["name"])
    ax.set_ylabel("score")
    ax.set_title("Recommender comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_popularity(popularity: PopularityRecommender, path: Path) -> None:
    top = list(popularity.item_scores.items())[:30]
    names = [str(k) for k, _ in top]
    values = [v for _, v in top]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(top)), values)
    ax.set_xticks(range(len(top)))
    ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("unique customers")
    ax.set_title("Top 30 products by popularity")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _save_samples(model, test_user_items, train_user_items, k, path) -> None:
    rows = []
    users = list(test_user_items.keys())[:10]
    for u in users:
        recs = model.recommend(train_user_items.get(u, set()), k=k)
        rows.append(
            {
                "customer_id": u,
                "train_items": "|".join(sorted(train_user_items.get(u, set()))[:5]),
                "test_items": "|".join(sorted(test_user_items.get(u, set()))[:5]),
                "recommendations": "|".join(recs),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


if __name__ == "__main__":
    main()
