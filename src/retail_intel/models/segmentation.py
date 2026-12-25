"""Customer segmentation models."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.mixture import GaussianMixture

from retail_intel.evaluation.clustering import evaluate_clustering


@dataclass
class ClusteringResult:
    name: str
    labels: np.ndarray
    n_clusters: int
    silhouette: float
    davies_bouldin: float
    calinski_harabasz: float
    model: Any = None


def _wrap(name: str, labels: np.ndarray, X: np.ndarray, model: Any) -> ClusteringResult:
    metrics = evaluate_clustering(X, labels)
    return ClusteringResult(
        name=name,
        labels=labels,
        n_clusters=metrics["n_clusters"],
        silhouette=metrics["silhouette"],
        davies_bouldin=metrics["davies_bouldin"],
        calinski_harabasz=metrics["calinski_harabasz"],
        model=model,
    )


def fit_kmeans(X: np.ndarray, k: int, seed: int = 42) -> ClusteringResult:
    model = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = model.fit_predict(X)
    return _wrap(f"kmeans_k{k}", labels, X, model)


def fit_gmm(X: np.ndarray, k: int, seed: int = 42) -> ClusteringResult:
    model = GaussianMixture(n_components=k, random_state=seed, n_init=5)
    labels = model.fit_predict(X)
    return _wrap(f"gmm_k{k}", labels, X, model)


def fit_dbscan(X: np.ndarray, eps: float = 0.5, min_samples: int = 10) -> ClusteringResult:
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    return _wrap(f"dbscan_eps{eps}", labels, X, model)


def profile_clusters(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Per-cluster mean/median of original RFM."""
    df = rfm.copy()
    df["cluster"] = labels
    return (
        df.groupby("cluster")
        .agg(
            size=("customer_id", "count"),
            recency_mean=("recency", "mean"),
            frequency_mean=("frequency", "mean"),
            monetary_mean=("monetary", "mean"),
            recency_median=("recency", "median"),
            frequency_median=("frequency", "median"),
            monetary_median=("monetary", "median"),
        )
        .round(2)
    )


def assign_labels(profile: pd.DataFrame) -> dict[int, str]:
    """Assign human-readable labels based on RFM ranks."""
    n = len(profile)
    if n == 1:
        return {int(profile.index[0]): "Only cluster"}
    r_rank = profile["recency_mean"].rank(ascending=True)
    f_rank = profile["frequency_mean"].rank(ascending=False)
    m_rank = profile["monetary_mean"].rank(ascending=False)
    score = r_rank + f_rank + m_rank
    ordered = score.sort_values().index.tolist()
    if n == 2:
        names = ["Champions", "At-risk"]
    elif n == 3:
        names = ["Champions", "Average", "At-risk"]
    elif n == 4:
        names = ["Champions", "Loyal", "Average", "At-risk"]
    elif n == 5:
        names = ["Champions", "Loyal", "Average", "Low-activity", "At-risk"]
    else:
        names = [f"Segment {i + 1}" for i in range(n)]
    return {int(cid): names[i] for i, cid in enumerate(ordered)}
