"""Tests for HybridRecommender."""

from retail_intel.models.hybrid import HybridRecommender


class _Stub:
    def __init__(self, recs):
        self._recs = list(recs)

    def recommend(self, user_items, k: int = 10):
        return list(self._recs)[:k]


def test_hybrid_combines_cf_and_rules():
    hybrid = HybridRecommender(
        popularity=_Stub(["P1"]),
        cf=_Stub(["A", "B"]),
        rules=_Stub(["C"]),
        weight_cf=1.0,
        weight_rules=1.0,
        candidate_pool=10,
    )
    recs = hybrid.recommend([], k=5)
    assert "A" in recs
    assert "C" in recs
    assert recs[0] == "A"


def test_hybrid_excludes_purchased():
    hybrid = HybridRecommender(
        popularity=_Stub(["P1", "P2", "P3"]),
        cf=_Stub(["A", "B"]),
        rules=_Stub(["C"]),
        weight_cf=1.0,
        weight_rules=1.0,
        candidate_pool=10,
    )
    recs = hybrid.recommend(["A"], k=5)
    assert "A" not in recs
    assert "B" in recs


def test_hybrid_fallback_to_popularity():
    hybrid = HybridRecommender(
        popularity=_Stub(["P1", "P2", "P3", "P4", "P5"]),
        cf=_Stub(["A"]),
        rules=_Stub([]),
        weight_cf=1.0,
        weight_rules=1.0,
        candidate_pool=10,
    )
    recs = hybrid.recommend([], k=5)
    assert len(recs) == 5
    assert "A" in recs
    assert "P1" in recs


def test_hybrid_respects_k():
    hybrid = HybridRecommender(
        popularity=_Stub(["P1", "P2", "P3"]),
        cf=_Stub(["A", "B", "C"]),
        rules=_Stub(["D"]),
        candidate_pool=10,
    )
    recs = hybrid.recommend([], k=2)
    assert len(recs) == 2


def test_hybrid_cf_weight_matters():
    hybrid = HybridRecommender(
        popularity=_Stub([]),
        cf=_Stub(["A"]),
        rules=_Stub(["B"]),
        weight_cf=10.0,
        weight_rules=1.0,
        candidate_pool=10,
    )
    recs = hybrid.recommend([], k=2)
    assert recs[0] == "A"
