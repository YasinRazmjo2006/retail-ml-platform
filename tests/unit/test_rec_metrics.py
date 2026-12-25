"""Tests for ranking metrics."""

import math

from retail_intel.evaluation.recommender import (
    average_precision_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_recall_perfect():
    assert recall_at_k(["A", "B", "C"], ["A", "B"], 10) == 1.0


def test_recall_zero():
    assert recall_at_k(["X", "Y", "Z"], ["A", "B"], 10) == 0.0


def test_recall_partial():
    assert recall_at_k(["A", "X", "Y"], ["A", "B"], 10) == 0.5


def test_precision_at_k():
    assert precision_at_k(["A", "X", "Y", "B"], ["A", "B"], 4) == 0.5


def test_precision_at_k_limit():
    assert precision_at_k(["A", "B", "C"], ["A", "B"], 2) == 1.0


def test_ap_perfect():
    assert average_precision_at_k(["A", "B"], ["A", "B"], 10) == 1.0


def test_ap_partial():
    assert average_precision_at_k(["X", "A", "Y", "B"], ["A", "B"], 10) == 0.5


def test_ap_single_hit():
    assert average_precision_at_k(["X", "Y", "A"], ["A"], 10) == 1.0 / 3


def test_ndcg_perfect():
    assert abs(ndcg_at_k(["A", "B"], ["A", "B"], 10) - 1.0) < 1e-9


def test_ndcg_partial():
    ndcg = ndcg_at_k(["X", "A"], ["A"], 10)
    expected = 1.0 / math.log2(3)
    assert abs(ndcg - expected) < 1e-9


def test_ndcg_zero():
    assert ndcg_at_k(["X", "Y"], ["A"], 10) == 0.0
