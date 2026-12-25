"""Tests for forecast metrics."""

import numpy as np

from retail_intel.evaluation.forecast import mae, rmse, smape


def test_mae_perfect():
    assert mae([1, 2, 3], [1, 2, 3]) == 0.0


def test_mae_basic():
    assert mae([1, 2, 3], [2, 3, 4]) == 1.0


def test_rmse_basic():
    assert abs(rmse([1, 2, 3], [2, 3, 4]) - 1.0) < 1e-9


def test_rmse_squared_penalty():
    # errors 1 and 3 -> sqrt(5)
    assert abs(rmse([0, 0], [1, 3]) - np.sqrt(5)) < 1e-9


def test_smape_perfect():
    assert smape([1, 2, 3], [1, 2, 3]) == 0.0


def test_smape_basic():
    # (2*|1-2|/(1+2) + 2*|2-2|/(2+2)) / 2 * 100 = (2/3)/2*100 = 33.33
    val = smape([1, 2], [2, 2])
    assert 33.0 < val < 34.0


def test_smape_zero_handling():
    assert smape([0, 0], [0, 0]) == 0.0
