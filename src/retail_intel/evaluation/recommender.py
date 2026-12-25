"""Ranking evaluation metrics."""

import math

import numpy as np


def recall_at_k(recommendations, test_items, k: int) -> float:
    test_set = set(test_items)
    if not test_set:
        return 0.0
    rec_k = list(recommendations)[:k]
    hits = len(set(rec_k) & test_set)
    return hits / len(test_set)


def precision_at_k(recommendations, test_items, k: int) -> float:
    rec_k = list(recommendations)[:k]
    test_set = set(test_items)
    hits = len(set(rec_k) & test_set)
    return hits / k if k > 0 else 0.0


def average_precision_at_k(recommendations, test_items, k: int) -> float:
    test_set = set(test_items)
    if not test_set:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for i, item in enumerate(list(recommendations)[:k], start=1):
        if item in test_set:
            hits += 1
            precision_sum += hits / i
    if hits == 0:
        return 0.0
    return precision_sum / min(len(test_set), k)


def ndcg_at_k(recommendations, test_items, k: int) -> float:
    test_set = set(test_items)
    if not test_set:
        return 0.0
    dcg = 0.0
    for i, item in enumerate(list(recommendations)[:k], start=1):
        if item in test_set:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(test_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_recommender(
    model,
    test_user_items: dict,
    train_user_items: dict,
    k: int = 10,
) -> dict:
    """Average metrics over all test users."""
    recalls, precisions, aps, ndcgs = [], [], [], []
    for user, test_items in test_user_items.items():
        train_items = train_user_items.get(user, set())
        recs = model.recommend(train_items, k=k)
        recalls.append(recall_at_k(recs, test_items, k))
        precisions.append(precision_at_k(recs, test_items, k))
        aps.append(average_precision_at_k(recs, test_items, k))
        ndcgs.append(ndcg_at_k(recs, test_items, k))
    return {
        "recall@k": float(np.mean(recalls)) if recalls else 0.0,
        "precision@k": float(np.mean(precisions)) if precisions else 0.0,
        "map@k": float(np.mean(aps)) if aps else 0.0,
        "ndcg@k": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "n_users": len(recalls),
    }
