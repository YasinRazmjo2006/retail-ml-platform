"""Item-item collaborative filtering (sparse cosine similarity)."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


class ItemItemCF:
    """Item-item CF via cosine similarity on a binary user-item matrix."""

    def __init__(self, min_similarity: float = 0.05) -> None:
        self.min_similarity = min_similarity
        self.items: list[str] = []
        self.item_to_idx: dict[str, int] = {}
        self.similarity = None

    def fit(self, df: pd.DataFrame) -> "ItemItemCF":
        pairs = df[["customer_id", "stock_code"]].drop_duplicates()
        users = pairs["customer_id"].unique()
        items = pairs["stock_code"].unique()
        self.items = list(items)
        self.item_to_idx = {it: i for i, it in enumerate(self.items)}
        user_to_idx = {u: i for i, u in enumerate(users)}

        rows = pairs["customer_id"].map(user_to_idx).values
        cols = pairs["stock_code"].map(self.item_to_idx).values
        data = np.ones(len(pairs), dtype=np.float32)
        matrix = csr_matrix(
            (data, (rows, cols)), shape=(len(users), len(self.items))
        )

        sim = cosine_similarity(matrix.T, dense_output=False)
        sim = sim.tocsr()
        sim.setdiag(0.0)
        if self.min_similarity > 0:
            sim.data[sim.data < self.min_similarity] = 0.0
        sim.eliminate_zeros()
        self.similarity = sim.astype(np.float32)
        return self

    def recommend(self, user_items, k: int = 10) -> list[str]:
        indices = [
            self.item_to_idx[it]
            for it in (user_items or [])
            if it in self.item_to_idx
        ]
        if not indices:
            return []
        sub = self.similarity[indices]
        sub_dense = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
        scores = sub_dense.sum(axis=0)
        for idx in indices:
            scores[idx] = 0.0
        ranked = [
            (self.items[i], float(scores[i]))
            for i in range(len(self.items))
            if scores[i] > 0
        ]
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return [it for it, _ in ranked[:k]]
