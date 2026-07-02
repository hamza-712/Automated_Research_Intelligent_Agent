"""Tests for Module 7 — query expansion (with a scripted LLM + toy embedder)."""

from aria.intelligence.query_expansion import QueryExpander, _dedupe_keep_order
from tests.helpers import FakeLLM


def test_dedupe_keeps_order_and_case_insensitive():
    out = _dedupe_keep_order(["XGBoost", "xgboost", "LightGBM", "  lightgbm "])
    assert out == ["XGBoost", "LightGBM"]


def test_expand_includes_seed_first():
    llm = FakeLLM(structured_reply={"keywords": ["gradient boosting", "LightGBM"]})
    qe = QueryExpander(llm=llm)
    out = qe.expand("XGBoost", n=5)
    assert out[0] == "XGBoost"
    assert "LightGBM" in out


def test_expand_dedupes_seed_against_candidates():
    llm = FakeLLM(structured_reply={"keywords": ["xgboost", "catboost"]})
    qe = QueryExpander(llm=llm)
    out = qe.expand("XGBoost", n=5)
    # seed not duplicated despite the model echoing it back
    assert sum(1 for q in out if q.lower() == "xgboost") == 1


def test_expand_falls_back_to_seed_on_llm_error():
    llm = FakeLLM(fail_times=99)  # always fails
    qe = QueryExpander(llm=llm)
    assert qe.expand("XGBoost") == ["XGBoost"]


def test_expand_respects_limit():
    llm = FakeLLM(structured_reply={"keywords": [f"kw{i}" for i in range(20)]})
    qe = QueryExpander(llm=llm)
    out = qe.expand("seed", n=3)
    assert len(out) <= 4  # seed + 3


def test_semantic_filter_drops_off_topic(fake_embedder):
    # one clearly off-topic candidate should be removed when filtering is on
    llm = FakeLLM(structured_reply={"keywords": ["boosting trees ensembles", "zzzz qqqq"]})
    qe = QueryExpander(llm=llm, embedder=fake_embedder)
    out = qe.expand("gradient boosting trees", n=5,
                    semantic_filter=True, min_relevance=0.30)
    assert "zzzz qqqq" not in out
    assert out[0] == "gradient boosting trees"
