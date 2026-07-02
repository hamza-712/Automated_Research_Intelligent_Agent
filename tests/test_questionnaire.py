"""Tests for Module 19 — the evaluator questionnaire (offline, deterministic)."""

from datetime import date

from aria.models import ChainNode, DailyDigest, Paper, PaperSummary
from aria.questionnaire import (
    aggregate_ratings,
    build_rating_sheet,
    llm_rate_sheet,
    render_sheet_markdown,
)
from tests.helpers import FakeLLM


def _digest():
    p1 = Paper(title="XGBoost", url="u1", arxiv_id="1603.02754", published=date(2016, 1, 1))
    p2 = Paper(title="LightGBM", url="u2", paper_id="s2-2", published=date(2017, 1, 1))
    summ = PaperSummary(problem="p", method="m", dataset="d", results="r",
                        limitations="l", future_directions="f")
    chain = [
        ChainNode(paper_uid=p1.uid, title="XGBoost", year=2016),
        ChainNode(paper_uid=p2.uid, title="LightGBM", year=2017, parent_uid=p1.uid,
                  relation_to_parent="extends", explanation="adds histogram binning",
                  similarity=0.7, confidence_tier="High", provenance=["similarity", "citation"]),
    ]
    return DailyDigest(seed="boosting", new_papers=[p1, p2],
                       summaries={p1.uid: summ, p2.uid: summ}, chain=chain), p1, p2


def test_build_rating_sheet_has_summary_and_edge_items():
    digest, p1, p2 = _digest()
    items = build_rating_sheet(digest)
    kinds = [it.kind for it in items]
    assert kinds.count("summary") == 2 and kinds.count("edge") == 1
    edge = next(it for it in items if it.kind == "edge")
    assert edge.tier == "High"
    assert "histogram binning" in edge.body


def test_render_sheet_markdown_lists_items():
    digest, *_ = _digest()
    md = render_sheet_markdown(build_rating_sheet(digest))
    assert "evaluation sheet" in md
    assert "XGBoost" in md and "LightGBM" in md
    assert "faithfulness: __" in md          # blank score fields present


def test_llm_rate_sheet_scores_every_item():
    digest, *_ = _digest()
    items = build_rating_sheet(digest)
    llm = FakeLLM(structured_reply={"faithfulness": 4, "coverage": 5, "usefulness": 4,
                                    "lineage_plausible": 5, "explanation_quality": 4})
    ratings = llm_rate_sheet(items, llm)
    assert len(ratings) == len(items)
    assert ratings[items[0].item_id]["faithfulness"] == 4
    edge_id = next(it.item_id for it in items if it.kind == "edge")
    assert ratings[edge_id]["lineage_plausible"] == 5     # edge schema, not summary


def test_aggregate_ratings_means_agreement_and_tier_trust():
    digest, p1, p2 = _digest()
    items = build_rating_sheet(digest)
    sid, eid = f"sum:{p1.uid}", f"edge:{p2.uid}"
    ratings = {
        "e1": {sid: {"faithfulness": 4, "coverage": 5, "usefulness": 4},
               eid: {"lineage_plausible": 5, "explanation_quality": 4}},
        "e2": {sid: {"faithfulness": 5, "coverage": 4, "usefulness": 4},
               eid: {"lineage_plausible": 4, "explanation_quality": 5}},
    }
    rep = aggregate_ratings(items, ratings)
    assert rep.n_evaluators == 2
    assert rep.dimension_means["faithfulness"] == 4.5
    assert rep.inter_rater_agreement == 1.0        # every pair within 1 Likert point
    assert rep.tier_trust == {"High": 4.5}         # mean plausibility for High-tier edges


def test_aggregate_detects_disagreement():
    items = build_rating_sheet(_digest()[0])
    sid = items[0].item_id
    ratings = {"e1": {sid: {"faithfulness": 1}}, "e2": {sid: {"faithfulness": 5}}}
    assert aggregate_ratings(items, ratings).inter_rater_agreement == 0.0   # |1-5| > 1
