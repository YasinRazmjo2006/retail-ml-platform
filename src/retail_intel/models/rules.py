"""Association-rule recommender via FP-Growth."""
import pandas as pd
from mlxtend.frequent_patterns import association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


class AssociationRulesRecommender:
    """Recommend consequents of matching antecedents."""

    def __init__(
        self,
        min_support: float = 0.005,
        min_confidence: float = 0.3,
        min_lift: float = 2.0,
        max_len: int = 3,
    ) -> None:
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.max_len = max_len
        self.item_to_rules: dict[str, list[tuple[frozenset, float]]] = {}
        self.n_rules: int = 0

    def fit(self, df: pd.DataFrame) -> "AssociationRulesRecommender":
        baskets = (
            df.groupby("invoice_no")["stock_code"]
            .apply(lambda s: sorted(set(s)))
            .tolist()
        )
        baskets = [b for b in baskets if len(b) >= 2]
        if not baskets:
            self.item_to_rules = {}
            return self

        te = TransactionEncoder()
        arr = te.fit(baskets).transform(baskets)
        df_bool = pd.DataFrame(arr, columns=te.columns_)

        freq = fpgrowth(
            df_bool,
            min_support=self.min_support,
            use_colnames=True,
            max_len=self.max_len,
        )
        if freq.empty:
            self.item_to_rules = {}
            return self

        try:
            rules = association_rules(
                freq,
                metric="confidence",
                min_threshold=self.min_confidence,
                num_itemsets=len(freq),
            )
        except TypeError:
            rules = association_rules(
                freq, metric="confidence", min_threshold=self.min_confidence
            )
        rules = rules[rules["lift"] >= self.min_lift]
        self.n_rules = len(rules)

        item_to_rules: dict[str, list[tuple[frozenset, float]]] = {}
        for _, row in rules.iterrows():
            ant = frozenset(row["antecedents"])
            cons = frozenset(row["consequents"])
            weight = float(row["confidence"] * row["lift"])
            for a in ant:
                item_to_rules.setdefault(a, []).append((cons, weight))
        self.item_to_rules = item_to_rules
        return self

    def recommend(self, user_items, k: int = 10) -> list[str]:
        scores: dict[str, float] = {}
        for it in user_items or []:
            for cons, weight in self.item_to_rules.get(it, []):
                for c in cons:
                    scores[c] = scores.get(c, 0.0) + weight
        for it in user_items or []:
            scores.pop(it, None)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return [it for it, _ in ranked[:k]]
