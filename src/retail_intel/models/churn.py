"""Churn classifier models."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from retail_intel.evaluation.churn import evaluate_classifier


@dataclass
class ChurnResult:
    name: str
    model: Any
    scaler: StandardScaler | None
    metrics: dict
    feature_importance: dict


def _prep_lr(X_train: np.ndarray, X_test: np.ndarray):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler


def _fi_from_importances(feature_names, importances) -> dict:
    return {str(n): float(v) for n, v in zip(feature_names, importances, strict=False)}


def fit_logistic(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_names,
    seed: int = 42,
    threshold: float = 0.5,
) -> ChurnResult:
    X_tr, X_te, scaler = _prep_lr(X_train, X_test)
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(X_tr, y_train)
    proba = model.predict_proba(X_te)[:, 1]
    metrics = evaluate_classifier(y_test, proba, threshold)
    fi = _fi_from_importances(feature_names, model.coef_[0])
    return ChurnResult("logistic_regression", model, scaler, metrics, fi)


def fit_random_forest(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_names,
    seed: int = 42,
    threshold: float = 0.5,
) -> ChurnResult:
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=10,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_classifier(y_test, proba, threshold)
    fi = _fi_from_importances(feature_names, model.feature_importances_)
    return ChurnResult("random_forest", model, None, metrics, fi)


def fit_lightgbm(
    X_train,
    y_train,
    X_test,
    y_test,
    feature_names,
    seed: int = 42,
    threshold: float = 0.5,
) -> ChurnResult:
    model = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=20,
        random_state=seed,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    metrics = evaluate_classifier(y_test, proba, threshold)
    fi = _fi_from_importances(feature_names, model.feature_importances_)
    return ChurnResult("lightgbm", model, None, metrics, fi)
