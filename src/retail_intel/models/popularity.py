"""Popularity-based recommender (cold-start baseline)."""
import pandas as pd


class PopularityRecommender:
    """Recommend the most popular items, excluding already-purchased."""

    def __init__(self, min_count: int = 5) -> None:
        self.min_count = min_count
        self.item_scores: dict[str, int] = {}
        self.top_items: list[str] = []

    def fit(self, df: pd.DataFrame) -> "PopularityRecommender":
        counts = (
            df.groupby("stock_code")["customer_id"]
            .nunique()
            .sort_values(ascending=False)
        )
        self.item_scores = counts.to_dict()
        self.top_items = counts[counts >= self.min_count].index.tolist()
        return self

    def recommend(self, user_items, k: int = 10) -> list[str]:
        excluded = set(user_items or [])
        recs = [it for it in self.top_items if it not in excluded]
        return recs[:k]
