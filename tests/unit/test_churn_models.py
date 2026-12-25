"""Tests for churn models and evaluation."""

import numpy as np
from sklearn.datasets import make_classification

from retail_intel.evaluation.churn import evaluate_classifier
from retail_intel.models.churn import (
    ChurnResult,
    fit_lightgbm,
    fit_logistic,
    fit_random_forest,
)

FEATURES = ["f1", "f2", "f3", "f4"]


def make_data(n: int = 300, seed: int = 42):
    X, y = make_classification(
        n_samples=n,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=seed,
    )
    cut = int(0.7 * n)
    return X[:cut], y[:cut], X[cut:], y[cut:]


def test_evaluate_classifier_perfect():
    y_true = np.array([0, 0, 1, 1, 1, 0])
    y_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.7, 0.3])
    m = evaluate_classifier(y_true, y_proba, threshold=0.5)
    assert m["roc_auc"] == 1.0
    assert m["tp"] == 3
    assert m["tn"] == 3
    assert m["fp"] == 0
    assert m["fn"] == 0
    assert m["f1"] == 1.0


def test_evaluate_classifier_threshold_effect():
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.4, 0.6, 0.7, 0.8])
    m_low = evaluate_classifier(y_true, y_proba, threshold=0.5)
    m_high = evaluate_classifier(y_true, y_proba, threshold=0.75)
    assert m_low["recall"] >= m_high["recall"]


def test_fit_logistic_basic():
    X_tr, y_tr, X_te, y_te = make_data()
    result = fit_logistic(X_tr, y_tr, X_te, y_te, FEATURES)
    assert isinstance(result, ChurnResult)
    assert result.name == "logistic_regression"
    assert result.scaler is not None
    assert result.metrics["roc_auc"] > 0.7
    assert set(result.feature_importance.keys()) == set(FEATURES)


def test_fit_random_forest_basic():
    X_tr, y_tr, X_te, y_te = make_data()
    result = fit_random_forest(X_tr, y_tr, X_te, y_te, FEATURES)
    assert result.name == "random_forest"
    assert result.scaler is None
    assert result.metrics["roc_auc"] > 0.7
    assert set(result.feature_importance.keys()) == set(FEATURES)


def test_fit_lightgbm_basic():
    X_tr, y_tr, X_te, y_te = make_data()
    result = fit_lightgbm(X_tr, y_tr, X_te, y_te, FEATURES)
    assert result.name == "lightgbm"
    assert result.scaler is None
    assert result.metrics["roc_auc"] > 0.7
    assert set(result.feature_importance.keys()) == set(FEATURES)
