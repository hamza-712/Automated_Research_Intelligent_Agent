"""Tests for Module 14 — the evaluation harness (deterministic, offline)."""

from aria.evaluation import (
    evaluate_chain,
    evaluate_chain_vs_gold,
    evaluate_digest,
    evaluate_summaries,
    evaluate_tier_reliability,
    rouge1,
    rougeL,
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


# --- rougeL ---------------------------------------------------------------- #
def test_rougeL_identical_is_one():
    assert rougeL("alpha beta gamma", "alpha beta gamma")["f1"] == 1.0


def test_rougeL_rewards_word_order():
    # Same unigrams, reversed order: ROUGE-1 is perfect but ROUGE-L is not.
    assert rouge1("a b c d", "d c b a")["f1"] == 1.0
    assert rougeL("a b c d", "d c b a")["f1"] < 1.0        # LCS length 1 of 4


def test_rougeL_empty_is_zero():
    assert rougeL("", "anything")["f1"] == 0.0


# --- summaries ------------------------------------------------------------- #
def test_evaluate_summaries_full_coverage(sample_papers):
    p = sample_papers[0]
    ev = evaluate_summaries([p], {p.uid: _summary(method="gradient boosting trees")})
    assert ev.n == 1
    assert ev.dimension_coverage == 1.0
    assert 0.0 < ev.abstract_overlap <= 1.0      # shares words with the abstract
    assert 0.0 < ev.abstract_overlap_rougeL <= 1.0
    assert ev.abstract_overlap_rougeL <= ev.abstract_overlap  # LCS <= unigram overlap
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


# --- gold-lineage validation (Phase 2) ------------------------------------- #
# gold lineage: a -> b -> c ; d is a founder of a second lineage with child e.
_GOLD_PARENT = {"a": None, "b": "a", "c": "b", "d": None, "e": "d"}
_LINEAGE_OF = {"a": "L1", "b": "L1", "c": "L1", "d": "L2", "e": "L2"}


def _nodes(parent):
    """Build ChainNodes from a predicted {uid: parent_uid} map."""
    return [ChainNode(paper_uid=u, title=u.upper(), parent_uid=p) for u, p in parent.items()]


def test_gold_perfect_reconstruction():
    ev = evaluate_chain_vs_gold(_nodes(_GOLD_PARENT), _GOLD_PARENT, _LINEAGE_OF)
    assert ev.n_scored == 5
    assert ev.parent_accuracy == 1.0
    assert ev.lineage_accuracy == 1.0
    assert ev.edge_precision == 1.0 and ev.edge_recall == 1.0 and ev.edge_f1 == 1.0
    assert ev.root_accuracy == 1.0


def test_gold_wrong_parent_same_lineage():
    # c's parent should be b, but we predict a — wrong parent, right lineage.
    pred = {"a": None, "b": "a", "c": "a", "d": None, "e": "d"}
    ev = evaluate_chain_vs_gold(_nodes(pred), _GOLD_PARENT, _LINEAGE_OF)
    assert ev.parent_accuracy == 2 / 3            # b, e right; c wrong
    assert ev.lineage_accuracy == 1.0             # c's wrong parent is still in L1
    assert ev.edge_recall == 2 / 3


def test_gold_cross_lineage_link_penalised():
    # e wrongly parented onto a foreign lineage's paper c.
    pred = {"a": None, "b": "a", "c": "b", "d": None, "e": "c"}
    ev = evaluate_chain_vs_gold(_nodes(pred), _GOLD_PARENT, _LINEAGE_OF)
    assert ev.lineage_accuracy == 2 / 3           # e crosses L2 -> L1
    assert ev.root_accuracy == 1.0                # d still correctly a root


def test_gold_ignores_unresolved_papers():
    # Only a and b were resolved/built; c,d,e missing from the chain.
    ev = evaluate_chain_vs_gold(_nodes({"a": None, "b": "a"}), _GOLD_PARENT, _LINEAGE_OF)
    assert ev.n_scored == 2
    assert ev.parent_accuracy == 1.0


def test_tier_reliability_separates_correct_from_wrong():
    gold = {"a": None, "b": "a", "c": "b", "d": "c", "e": None}
    chain = [
        ChainNode(paper_uid="a", title="A"),
        ChainNode(paper_uid="b", title="B", parent_uid="a", confidence_tier="High"),       # correct
        ChainNode(paper_uid="c", title="C", parent_uid="b", confidence_tier="High"),       # correct
        ChainNode(paper_uid="d", title="D", parent_uid="a", confidence_tier="Candidate"),  # wrong parent
        ChainNode(paper_uid="e", title="E", parent_uid="a", confidence_tier="Weak"),       # should be root
    ]
    rel = evaluate_tier_reliability(chain, gold)
    assert rel["High"] == {"n": 2, "correct": 2, "precision": 1.0}
    assert rel["Candidate"]["precision"] == 0.0
    assert rel["Weak"]["precision"] == 0.0             # edge off a gold root is wrong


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
