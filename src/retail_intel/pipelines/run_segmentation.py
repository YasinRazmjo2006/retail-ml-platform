"""Run the customer segmentation pipeline."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from retail_intel.evaluation.clustering import elbow_inertia
from retail_intel.features.rfm import compute_rfm, transform_rfm
from retail_intel.models.segmentation import (
    assign_labels,
    fit_dbscan,
    fit_gmm,
    fit_kmeans,
    profile_clusters,
)

ROOT = Path(__file__).resolve().parents[3]
TRANSACTIONS = ROOT / "data" / "processed" / "transactions.parquet"
CONFIG = ROOT / "configs" / "segmentation.yaml"
MODELS_DIR = ROOT / "artifacts" / "models"
REPORTS_DIR = ROOT / "artifacts" / "reports"
RFM_OUT = ROOT / "data" / "processed" / "rfm.parquet"


def load_config() -> dict:
    with CONFIG.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    cfg = load_config()
    seed = cfg["seed"]
    np.random.seed(seed)

    print("[1/6] Loading transactions...")
    df = pd.read_parquet(TRANSACTIONS)
    print(f"      {len(df):,} rows")

    print("[2/6] Building RFM...")
    rfm = compute_rfm(df)
    print(f"      {len(rfm):,} customers")
    print(
        f"      recency:   mean={rfm['recency'].mean():.1f}  median={rfm['recency'].median():.0f}"
    )
    print(
        f"      frequency: mean={rfm['frequency'].mean():.2f}  median={rfm['frequency'].median():.0f}"
    )
    print(
        f"      monetary:  mean={rfm['monetary'].mean():.2f}  median={rfm['monetary'].median():.0f}"
    )

    print("[3/6] Preprocessing...")
    X_df = transform_rfm(rfm)
    X = X_df[["recency", "frequency", "monetary"]].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("[4/6] Fitting models...")
    k_values = list(range(cfg["k_range"]["min"], cfg["k_range"]["max"] + 1))
    inertia = elbow_inertia(X_scaled, k_values, seed=seed)
    results = [fit_kmeans(X_scaled, k, seed=seed) for k in k_values]
    best = max(results, key=lambda r: r.silhouette)
    print(f"      Best KMeans: k={best.n_clusters}  silhouette={best.silhouette:.3f}")

    comparison = [
        {
            "name": r.name,
            "n_clusters": r.n_clusters,
            "silhouette": round(r.silhouette, 4),
            "davies_bouldin": round(r.davies_bouldin, 4),
        }
        for r in results
    ]
    if cfg.get("run_gmm"):
        gmm = fit_gmm(X_scaled, best.n_clusters, seed=seed)
        comparison.append(
            {
                "name": gmm.name,
                "n_clusters": gmm.n_clusters,
                "silhouette": round(gmm.silhouette, 4),
                "davies_bouldin": round(gmm.davies_bouldin, 4),
            }
        )
    if cfg.get("run_dbscan"):
        db = fit_dbscan(X_scaled, eps=cfg["dbscan_eps"], min_samples=cfg["dbscan_min_samples"])
        comparison.append(
            {
                "name": db.name,
                "n_clusters": db.n_clusters,
                "silhouette": round(db.silhouette, 4),
                "davies_bouldin": round(db.davies_bouldin, 4),
            }
        )
    comparison_df = pd.DataFrame(comparison)
    print()
    print(comparison_df.to_string(index=False))

    final_k = cfg.get("final_k") or best.n_clusters
    print(f"\n[5/6] Refitting final KMeans with k={final_k}...")
    final_model = KMeans(n_clusters=final_k, random_state=seed, n_init=10)
    labels = final_model.fit_predict(X_scaled)

    profile = profile_clusters(rfm, labels)
    business = assign_labels(profile)
    profile["business_label"] = [business[c] for c in profile.index]
    print(profile.to_string())

    RFM_OUT.parent.mkdir(parents=True, exist_ok=True)
    rfm_out = rfm.copy()
    rfm_out["cluster"] = labels
    rfm_out["business_label"] = [business[c] for c in labels]
    rfm_out.to_parquet(RFM_OUT, index=False)
    print(f"\n      Saved RFM: {RFM_OUT}")

    print("[6/6] Saving artifacts...")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "scaler": scaler,
            "model": final_model,
            "feature_names": ["recency", "frequency", "monetary"],
            "final_k": final_k,
            "labels": business,
        },
        MODELS_DIR / "segmentation.joblib",
    )
    manifest = {
        "phase": "segmentation",
        "seed": seed,
        "final_k": final_k,
        "best_k_by_silhouette": int(best.n_clusters),
        "silhouette": float(best.silhouette),
        "n_customers": len(rfm),
        "business_labels": {str(k): v for k, v in business.items()},
        "config": cfg,
    }
    (MODELS_DIR / "segmentation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    profile.to_csv(REPORTS_DIR / "segmentation_profile.csv")
    comparison_df.to_csv(REPORTS_DIR / "segmentation_comparison.csv", index=False)

    _plot_elbow(inertia, REPORTS_DIR / "segmentation_elbow.png")
    _plot_silhouette(results, REPORTS_DIR / "segmentation_silhouette.png")
    _plot_scatter(X_scaled, labels, REPORTS_DIR / "segmentation_scatter.png")
    _plot_heatmap(profile, REPORTS_DIR / "segmentation_heatmap.png")

    print("\nDone.")
    print(f"  model:  {MODELS_DIR}/segmentation.joblib")
    print(f"  plots:  {REPORTS_DIR}/segmentation_*.png")


def _plot_elbow(inertia, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ks = sorted(inertia.keys())
    ax.plot(ks, [inertia[k] for k in ks], marker="o")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertia")
    ax.set_title("KMeans elbow")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_silhouette(results, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        [r.n_clusters for r in results], [r.silhouette for r in results], marker="o", color="C1"
    )
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette")
    ax.set_title("Silhouette vs k")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_scatter(X, labels, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for c in sorted(set(labels.tolist())):
        mask = labels == c
        ax.scatter(X[mask, 0], X[mask, 2], s=6, alpha=0.4, label=f"C{c}")
    ax.set_xlabel("recency (scaled)")
    ax.set_ylabel("monetary (scaled)")
    ax.set_title("Clusters (recency vs monetary)")
    ax.legend(markerscale=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_heatmap(profile, path):
    cols = ["recency_mean", "frequency_mean", "monetary_mean"]
    data = profile[cols].values
    data_norm = (data - data.mean(axis=0)) / (data.std(axis=0) + 1e-9)
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(data_norm, aspect="auto", cmap="RdYlGn")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=20)
    ax.set_yticks(range(len(profile)))
    ax.set_yticklabels([f"C{i}" for i in profile.index])
    ax.set_title("Cluster profiles (z-scored)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
