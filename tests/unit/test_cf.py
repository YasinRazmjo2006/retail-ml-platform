"""Tests for ItemItemCF."""

import pandas as pd

from retail_intel.models.cf import ItemItemCF


def make_cf_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 2, 2, 3, 3, 4, 4, 5],
            "stock_code": ["A", "B", "A", "B", "C", "A", "B", "C", "D", "E"],
        }
    )


def test_cf_fit_builds_square_similarity():
    model = ItemItemCF(min_similarity=0.0).fit(make_cf_data())
    assert model.similarity.shape == (len(model.items), len(model.items))


def test_cf_diagonal_is_zero():
    model = ItemItemCF(min_similarity=0.0).fit(make_cf_data())
    for i in range(len(model.items)):
        assert model.similarity[i, i] == 0.0


def test_cf_ranks_cooccurring_item_first():
    model = ItemItemCF(min_similarity=0.0).fit(make_cf_data())
    recs = model.recommend(["A"], k=5)
    assert recs[0] == "B"


def test_cf_excludes_purchased_items():
    model = ItemItemCF(min_similarity=0.0).fit(make_cf_data())
    recs = model.recommend(["A", "B"], k=5)
    assert "A" not in recs
    assert "B" not in recs


def test_cf_unknown_items_return_empty():
    model = ItemItemCF(min_similarity=0.0).fit(make_cf_data())
    recs = model.recommend(["UNKNOWN"], k=5)
    assert recs == []


def test_cf_respects_k():
    model = ItemItemCF(min_similarity=0.0).fit(make_cf_data())
    recs = model.recommend(["A"], k=1)
    assert len(recs) == 1
