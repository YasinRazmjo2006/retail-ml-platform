"""Hybrid recommender: CF + association rules + popularity fallback."""

from retail_intel.models.cf import ItemItemCF
from retail_intel.models.popularity import PopularityRecommender
from retail_intel.models.rules import AssociationRulesRecommender


class HybridRecommender:
    """Combine CF and association rules, fall back to popularity."""

    def __init__(
        self,
        popularity: PopularityRecommender,
        cf: ItemItemCF,
        rules: AssociationRulesRecommender,
        weight_cf: float = 0.6,
        weight_rules: float = 0.4,
        candidate_pool: int = 20,
    ) -> None:
        self.popularity = popularity
        self.cf = cf
        self.rules = rules
        self.weight_cf = weight_cf
        self.weight_rules = weight_rules
        self.candidate_pool = candidate_pool

    def recommend(self, user_items, k: int = 10) -> list[str]:
        user_items = list(user_items or [])
        cf_recs = self.cf.recommend(user_items, k=self.candidate_pool)
        rules_recs = self.rules.recommend(user_items, k=self.candidate_pool)

        scores: dict[str, float] = {}
        for i, item in enumerate(cf_recs):
            scores[item] = scores.get(item, 0.0) + self.weight_cf / (i + 1)
        for i, item in enumerate(rules_recs):
            scores[item] = scores.get(item, 0.0) + self.weight_rules / (i + 1)

        purchased = set(user_items)
        for it in purchased:
            scores.pop(it, None)

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        result = [it for it, _ in ranked[:k]]

        # Fallback to popularity when signal is weak
        if len(result) < k:
            seen = set(result) | purchased
            pop_recs = self.popularity.recommend(user_items, k=k * 3)
            for it in pop_recs:
                if it not in seen:
                    result.append(it)
                    seen.add(it)
                    if len(result) >= k:
                        break

        return result[:k]
