"""Tests for segmentation models and evaluation."""

import numpy as np
import pandas as pd

from retail_intel.evaluation.clustering import elbow_inertia, evaluate_clustering
from retail_intel.models.segmentation import (
    ClusteringResult,
    assign_labels,
    fit_dbscan,
    fit_gmm,
    fit_kmeans,
    profile_clusters,
)


def make_blobs():
    rng = np.random.default_rng(42)
    return np.vstack(
        [
            rng.normal(loc=0.0, scale=0.2, size=(30, 3)),
            rng.normal(loc=5.0, scale=0.2, size=(30, 3)),
            rng.normal(loc=10.0, scale=0.2, size=(30, 3)),
        ]
    )


def test_evaluate_clustering_basic():
    X = make_blobs()
    labels = np.array([0] * 30 + [1] * 30 + [2] * 30)
    metrics = evaluate_clustering(X, labels)
    assert metrics["n_clusters"] == 3
    assert metrics["silhouette"] > 0.5
    assert metrics["davies_bouldin"] < 1.0
    assert metrics["calinski_harabasz"] > 100


def test_evaluate_clustering_single_cluster():
    X = make_blobs()
    labels = np.zeros(len(X), dtype=int)
    metrics = evaluate_clustering(X, labels)
    assert metrics["n_clusters"] == 1
    assert np.isnan(metrics["silhouette"])


def test_elbow_inertia_decreasing():
    X = make_blobs()
    inertia = elbow_inertia(X, [1, 2, 3, 4], seed=42)
    assert set(inertia.keys()) == {1, 2, 3, 4}
    assert inertia[1] > inertia[2] > inertia[3]


def test_fit_kmeans_recovers_blobs():
    X = make_blobs()
    result = fit_kmeans(X, k=3, seed=42)
    assert isinstance(result, ClusteringResult)
    assert result.n_clusters == 3
    assert result.silhouette > 0.5


def test_fit_gmm_recovers_blobs():
    X = make_blobs()
    result = fit_gmm(X, k=3, seed=42)
    assert result.n_clusters == 3
    assert result.silhouette > 0.5


def test_fit_dbscan_finds_clusters():
    X = make_blobs()
    result = fit_dbscan(X, eps=1.0, min_samples=5)
    assert result.n_clusters == 3


def test_profile_clusters():
    rfm = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4, 5, 6],
            "recency": [10, 20, 100, 110, 200, 210],
            "frequency": [5, 6, 3, 2, 1, 1],
            "monetary": [500, 600, 200, 150, 50, 40],
        }
    )
    labels = np.array([0, 0, 1, 1, 2, 2])
    profile = profile_clusters(rfm, labels)
    assert list(profile.index) == [0, 1, 2]
    assert profile.loc[0, "size"] == 2
    assert profile.loc[0, "monetary_mean"] == 550.0
    assert profile.loc[2, "recency_mean"] == 205.0


def test_assign_labels_distinct():
    profile = pd.DataFrame(
        {
            "size": [2, 2, 2, 2],
            "recency_mean": [10, 50, 100, 200],
            "frequency_mean": [10, 5, 3, 1],
            "monetary_mean": [1000, 500, 200, 50],
        },
        index=[0, 1, 2, 3],
    )
    labels = assign_labels(profile)
    assert len(labels) == 4
    assert len(set(labels.values())) == 4
    assert labels[0] == "Champions"
