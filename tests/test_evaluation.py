"""Tests for Module 14 — the evaluation harness (deterministic, offline)."""

from aria.evaluation import (
    evaluate_chain,
    evaluate_digest,
    evaluate_summaries,
    rouge1,
)
from aria.models import ChainNode, DailyDigest, PaperSummary


def _summary(**over) -> PaperSummary:
    base = dict(problem="p", method="m", dataset="d", results="r",
                limitations="l", future_directions="f")
    base.update(over)
    return PaperSummary(**base)


# --- rouge1 ---------------------------------------------------------------- #
def test_rouge1_identical_is_one():
    assert rouge1("alpha beta gamma", "alpha beta gamma")["f1"] == 1.0


def test_rouge1_disjoint_is_zero():
    assert rouge1("alpha beta", "gamma delta")["f1"] == 0.0


def test_rouge1_empty_is_zero():
    assert rouge1("", "anything")["f1"] == 0.0


# --- summaries ------------------------------------------------------------- #
def test_evaluate_summaries_full_coverage(sample_papers):
    p = sample_papers[0]
    ev = evaluate_summaries([p], {p.uid: _summary(method="gradient boosting trees")})
    assert ev.n == 1
    assert ev.dimension_coverage == 1.0
    assert 0.0 < ev.abstract_overlap <= 1.0      # shares words with the abstract
    assert ev.avg_words_per_dimension > 0


def test_evaluate_summaries_partial_coverage(sample_papers):
    p = sample_papers[0]
    ev = evaluate_summaries(
        [p], {p.uid: _summary(method="", dataset="", results="", limitations="")})
    assert ev.dimension_coverage == 2 / 6         # only problem + future_directions of 6


# --- chain ----------------------------------------------------------------- #
def _linear_chain():
    return [
        ChainNode(paper_uid="a", title="A", year=2016),
        ChainNode(paper_uid="b", title="B", year=2017, parent_uid="a", similarity=0.8),
        ChainNode(paper_uid="c", title="C", year=2018, parent_uid="b", similarity=0.6),
    ]


def test_evaluate_chain_metrics():
    ev = evaluate_chain(_linear_chain())
    assert (ev.n_nodes, ev.n_edges, ev.n_roots) == (3, 2, 1)
    assert ev.temporal_consistency == 1.0
    assert abs(ev.mean_edge_similarity - 0.7) < 1e-9
    assert ev.connectivity == 1.0
    assert ev.longest_line == 3


def test_evaluate_chain_detects_temporal_violation():
    nodes = [
        ChainNode(paper_uid="a", title="A", year=2020),
        ChainNode(paper_uid="b", title="B", year=2010, parent_uid="a", similarity=0.5),
    ]
    assert evaluate_chain(nodes).temporal_consistency == 0.0


def test_evaluate_empty_chain():
    ev = evaluate_chain([])
    assert ev.n_nodes == 0
    assert ev.connectivity == 0.0
    assert ev.longest_line == 0
    assert ev.temporal_consistency == 1.0          # vacuously consistent


# --- digest roll-up -------------------------------------------------------- #
def test_evaluate_digest(sample_papers):
    p = sample_papers[0]
    digest = DailyDigest(
        seed="X", fetched_count=3, new_count=1, new_papers=[p],
        summaries={p.uid: _summary()},
        chain=[ChainNode(paper_uid=p.uid, title=p.title, year=2016)],
    )
    out = evaluate_digest(digest)
    assert out["seed"] == "X"
    assert out["summary"]["n"] == 1
    assert out["chain"]["n_nodes"] == 1
