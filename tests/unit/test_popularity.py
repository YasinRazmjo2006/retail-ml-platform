"""Tests for popularity recommender."""

import pandas as pd

from retail_intel.models.popularity import PopularityRecommender


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": [1, 1, 2, 3, 4, 5, 5, 5],
            "stock_code": ["A", "B", "A", "A", "C", "A", "B", "C"],
        }
    )


def test_popularity_ranks_top_item_first():
    model = PopularityRecommender(min_count=1).fit(make_df())
    recs = model.recommend([], k=10)
    assert recs[0] == "A"


def test_popularity_respects_min_count():
    model = PopularityRecommender(min_count=4).fit(make_df())
    # A has 4 unique customers, B has 2, C has 2
    assert set(model.top_items) == {"A"}


def test_popularity_excludes_purchased_items():
    model = PopularityRecommender(min_count=1).fit(make_df())
    recs = model.recommend(["A"], k=10)
    assert "A" not in recs


def test_popularity_respects_k():
    model = PopularityRecommender(min_count=1).fit(make_df())
    recs = model.recommend([], k=2)
    assert len(recs) == 2
