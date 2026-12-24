"""Tests for AssociationRulesRecommender."""
import pandas as pd

from retail_intel.models.rules import AssociationRulesRecommender


def make_baskets() -> pd.DataFrame:
    return pd.DataFrame({
        "invoice_no": ["I1", "I1", "I2", "I2", "I3", "I3",
                       "I4", "I4", "I4", "I5", "I6"],
        "stock_code": ["A", "B", "A", "B", "A", "B",
                       "A", "B", "C", "A", "D"],
    })


def make_model() -> AssociationRulesRecommender:
    return AssociationRulesRecommender(
        min_support=0.5, min_confidence=0.5, min_lift=1.0, max_len=3
    )


def test_rules_fit_finds_rules():
    model = make_model().fit(make_baskets())
    assert model.n_rules > 0


def test_rules_recommend_includes_consequent():
    model = make_model().fit(make_baskets())
    recs = model.recommend(["A"], k=5)
    assert "B" in recs


def test_rules_recommend_excludes_purchased():
    model = make_model().fit(make_baskets())
    recs = model.recommend(["A"], k=5)
    assert "A" not in recs


def test_rules_no_match_returns_empty():
    model = make_model().fit(make_baskets())
    recs = model.recommend(["D"], k=5)
    assert recs == []


def test_rules_all_singleton_invoices_returns_empty():
    df = pd.DataFrame({
        "invoice_no": ["I1", "I2", "I3"],
        "stock_code": ["A", "B", "C"],
    })
    model = AssociationRulesRecommender().fit(df)
    assert model.item_to_rules == {}
