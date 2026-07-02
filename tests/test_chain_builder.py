"""Tests for Module 9 — research-chain builder (offline, deterministic).

Skipped if networkx isn't installed. Uses a tiny controlled embedder so the
evolution lineage is exact and assertable without a real model.
"""

import math
import re
from datetime import date

import pytest

pytest.importorskip("networkx")
import networkx as nx  # noqa: E402

from aria.intelligence.chain_builder import (  # noqa: E402
    ChainBuilder,
    _canonical_relation,
    _edge_confidence,
    _tier,
)
from aria.models import Paper, RelationVerdict  # noqa: E402
from tests.helpers import FakeLLM  # noqa: E402


class SeqEmbedder:
    """Maps the integer in a text to a 2-D unit vector on a circle.

    Consecutive integers sit 12° apart, so paper k is most similar to paper k-1 —
    a clean, predictable evolution sequence.
    """

    def encode(self, texts, batch_size: int = 32):
        return [self._vec(t) for t in texts]

    def encode_one(self, text):
        return self._vec(text)

    @staticmethod
    def _vec(text):
        m = re.search(r"\d+", text)
        k = int(m.group()) if m else 0
        ang = math.radians(k * 12)
        return [math.cos(ang), math.sin(ang)]


def _seq_papers():
    return [
        Paper(title=f"Method {k}", abstract="boosting", url=f"u{k}",
              source="arxiv", arxiv_id=f"id{k}", published=date(2009 + k, 1, 1))
        for k in range(1, 5)
    ]


def test_builds_linear_evolution_chain():
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    g = cb.build(_seq_papers())
    assert nx.is_directed_acyclic_graph(g)
    assert all(g.in_degree(n) <= 1 for n in g.nodes())   # one ancestor per node
    assert len(cb.roots(g)) == 1                          # one foundational seed
    assert len(cb.main_path(g)) == 4                      # spans the whole lineage


def test_edges_point_forward_in_time():
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    g = cb.build(_seq_papers())
    assert g.number_of_edges() > 0
    for u, v in g.edges():
        assert (g.nodes[u]["year"] or 0) <= (g.nodes[v]["year"] or 0)


def test_parent_is_closest_earlier_paper():
    papers = _seq_papers()
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    g = cb.build(papers)
    by_title = {n.title: n for n in cb.to_chain_nodes(g)}
    assert by_title["Method 4"].parent_uid == papers[2].uid   # parent of 4 is 3
    assert by_title["Method 2"].parent_uid == papers[0].uid   # parent of 2 is 1
    assert by_title["Method 1"].parent_uid is None            # the root


def test_high_threshold_yields_no_edges():
    cb = ChainBuilder(embedder=SeqEmbedder())
    g = cb.build(_seq_papers(), min_similarity=0.999)
    assert g.number_of_edges() == 0
    assert len(cb.roots(g)) == 4
    assert len(cb.main_path(g)) == 1   # no edges -> a single-node path


def test_to_chain_nodes_and_render(fake_embedder, sample_papers):
    cb = ChainBuilder(embedder=fake_embedder, min_similarity=0.0)
    g = cb.build(sample_papers)
    nodes = cb.to_chain_nodes(g)
    assert len(nodes) == len(sample_papers)
    assert "XGBoost" in cb.render_text(g)


def test_single_paper_has_no_edges(fake_embedder, sample_papers):
    cb = ChainBuilder(embedder=fake_embedder)
    g = cb.build(sample_papers[:1])
    assert g.number_of_nodes() == 1
    assert cb.main_path(g) == [sample_papers[0].uid]


# --- Sprint 5: honest, verified, confidence-scored edges ------------------- #
def test_unverified_edges_do_not_claim_lineage():
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    node = {n.title: n for n in cb.to_chain_nodes(cb.build(_seq_papers()))}["Method 4"]
    assert node.relation_to_parent == "related"          # NOT "extends"
    assert node.provenance == ["similarity"]
    assert node.direction_basis == "temporal"            # inferred, flagged
    assert node.confidence is not None
    assert node.confidence_tier in ("Candidate", "Weak")  # similarity-only ceiling


def test_verify_edges_adds_type_explanation_provenance():
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    papers = _seq_papers()
    g = cb.build(papers)
    llm = FakeLLM(structured_reply={"relation_type": "extends",
                                    "explanation": "adds histogram binning",
                                    "confidence": 0.9})
    assert cb.verify_edges(g, papers, llm) >= 1
    node = {n.title: n for n in cb.to_chain_nodes(g)}["Method 4"]
    assert node.relation_to_parent == "extends"
    assert node.explanation == "adds histogram binning"
    assert "llm" in node.provenance


def test_verify_edges_is_best_effort_and_capped():
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    papers = _seq_papers()
    # A failing LLM must not crash and must leave edges in their honest state.
    g = cb.build(papers)
    assert cb.verify_edges(g, papers, FakeLLM(fail_times=99)) == 0
    assert {n.title: n for n in cb.to_chain_nodes(g)}["Method 4"].relation_to_parent == "related"
    # max_edges caps how many are verified.
    g2 = cb.build(papers)
    llm = FakeLLM(structured_reply={"relation_type": "improves", "explanation": "e",
                                    "confidence": 0.8})
    assert cb.verify_edges(g2, papers, llm, max_edges=1) == 1


def test_edge_confidence_semantics():
    assert _edge_confidence(0.8, None) < 0.8                     # unverified is modest
    assert _edge_confidence(0.8, RelationVerdict(relation_type="unrelated",
                                                 confidence=0.9)) < 0.2   # collapses
    extends = RelationVerdict(relation_type="extends", confidence=0.9)
    parallel = RelationVerdict(relation_type="parallel", confidence=0.9)
    assert _edge_confidence(0.8, extends) > _edge_confidence(0.8, parallel)


def test_tier_provenance_ceiling():
    assert _tier(0.95, ["similarity"]) == "Candidate"           # similarity-only caps
    assert _tier(0.95, ["similarity", "citation", "llm"]) == "High"
    assert _tier(0.50, ["similarity", "co-citation"]) == "Medium"
    assert _tier(0.20, ["similarity"]) == "Weak"


def test_relation_synonyms_normalised():
    assert _canonical_relation("Builds On") == "extends"
    assert _canonical_relation("competes") == "compares"
    assert _canonical_relation("improves") == "improves"
    assert _canonical_relation("banana") == "related"           # unknown -> honest fallback
