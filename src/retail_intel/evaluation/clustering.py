"""Clustering evaluation helpers."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def evaluate_clustering(X: np.ndarray, labels: np.ndarray) -> dict:
    """Compute standard clustering metrics."""
    labels = np.asarray(labels)
    n_clusters = len(set(labels.tolist())) - (1 if -1 in labels else 0)
    if n_clusters < 2:
        return {
            "n_clusters": n_clusters,
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "calinski_harabasz": float("nan"),
        }
    return {
        "n_clusters": n_clusters,
        "silhouette": float(silhouette_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def elbow_inertia(X: np.ndarray, k_values: list[int], seed: int = 42) -> dict[int, float]:
    """Compute KMeans inertia for a range of k."""
    out = {}
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=seed, n_init=10)
        model.fit(X)
        out[k] = float(model.inertia_)
    return out
