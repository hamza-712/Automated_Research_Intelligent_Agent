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
    DEFAULT_MIN_SIMILARITY,
    ChainBuilder,
    _calibrated_threshold,
    _canonical_relation,
    _edge_confidence,
    _tier,
    build_citation_index,
    build_coupling_index,
)
from aria.models import Paper, Reference, RelationVerdict  # noqa: E402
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


# --- Sprint 6: citation-grounded edges ------------------------------------- #
def _ref(to_key: str, **over) -> Reference:
    """A Reference to paper `id<k>` in the SeqEmbedder corpus (uid == arxiv id)."""
    base = dict(cited_paper_id=None, cited_arxiv=to_key, cited_doi=None)
    base.update(over)
    return Reference(**base)


def test_build_citation_index_matches_by_any_identifier():
    papers = [
        Paper(title="A", url="u", arxiv_id="1601.1", paper_id="pidA"),
        Paper(title="B", url="u", doi="10.5/b", paper_id="pidB"),
    ]
    refs = {
        papers[1].uid: [                       # B cites A (by paperId) + an outsider
            Reference(cited_paper_id="pidA", cited_arxiv=None, cited_doi=None),
            Reference(cited_paper_id="outsider", cited_arxiv=None, cited_doi=None),
        ]
    }
    idx = build_citation_index(papers, refs)
    assert list(idx[papers[1].uid]) == [papers[0].uid]      # outsider dropped


def test_citation_grounds_the_similarity_pick():
    papers = _seq_papers()                      # Method 1..4, each most similar to k-1
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    # Method 4's similarity parent is Method 3; a citation to Method 3 *grounds* that edge.
    idx = build_citation_index(papers, {papers[3].uid: [_ref("id3", is_influential=True)]})
    node = {n.title: n for n in cb.to_chain_nodes(cb.build(papers, citations=idx))}["Method 4"]
    assert node.parent_uid == papers[2].uid                 # still Method 3 (similarity)
    assert "citation" in node.provenance                    # but now evidenced
    assert node.direction_basis == "citation"


def test_citation_does_not_override_a_more_similar_uncited_paper():
    papers = _seq_papers()
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    # Method 4 cites Method 1, but is far more *similar* to Method 3 -> similarity wins
    # (citation grounds/rescues, it does not drag the parent onto an older cited paper).
    idx = build_citation_index(papers, {papers[3].uid: [_ref("id1", is_influential=True)]})
    node = {n.title: n for n in cb.to_chain_nodes(cb.build(papers, citations=idx))}["Method 4"]
    assert node.parent_uid == papers[2].uid                 # Method 3, uncited
    assert node.direction_basis == "temporal"               # not citation-grounded


def test_citation_rescues_link_below_similarity_floor():
    papers = _seq_papers()
    # Floor so high nothing links structurally; a citation recovers the (Method 4 -> its most
    # similar cited predecessor, Method 3) edge that similarity alone would have dropped.
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.999)
    idx = build_citation_index(papers, {papers[3].uid: [_ref("id3", is_influential=True),
                                                        _ref("id1")]})
    node = {n.title: n for n in cb.to_chain_nodes(cb.build(papers, citations=idx))}["Method 4"]
    assert node.parent_uid == papers[2].uid                 # rescued to most-similar cited
    assert "citation" in node.provenance


def test_substantive_citation_lifts_confidence_over_perfunctory():
    papers = _seq_papers()
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)

    def tier_for(intents, influential=False):
        refs = {papers[3].uid: [_ref("id3", intents=intents, is_influential=influential)]}
        idx = build_citation_index(papers, refs)
        n = {x.title: x for x in cb.to_chain_nodes(cb.build(papers, citations=idx))}["Method 4"]
        return n.confidence, n.confidence_tier

    subst_conf, subst_tier = tier_for(("methodology",))
    perf_conf, perf_tier = tier_for(("background",))
    assert subst_conf > perf_conf                           # substantive scores higher
    assert subst_tier == "Medium"                           # citation (no LLM) -> Medium
    assert perf_tier == "Candidate"                         # perfunctory stays a candidate


def test_no_citations_falls_back_to_similarity():
    papers = _seq_papers()
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    node = {n.title: n for n in cb.to_chain_nodes(cb.build(papers, citations={}))}["Method 4"]
    assert node.parent_uid == papers[2].uid                 # Method 3, unchanged
    assert node.direction_basis == "temporal"


def test_edge_confidence_citation_semantics():
    uncited = _edge_confidence(0.8, None)
    perfunctory = _edge_confidence(0.8, None, cited=True, substantive=False)
    substantive = _edge_confidence(0.8, None, cited=True, substantive=True)
    assert substantive > perfunctory > uncited


def test_tier_high_requires_citation_and_llm():
    assert _tier(0.7, ["similarity", "citation"]) == "Medium"          # citation alone
    assert _tier(0.7, ["similarity", "citation", "llm"]) == "High"     # + LLM confirmation


class _NamedEmbedder(SeqEmbedder):
    def __init__(self, name):
        self.model_name = name


def test_calibrated_threshold_per_embedder():
    assert _calibrated_threshold(_NamedEmbedder("sentence-transformers/all-MiniLM-L6-v2")) == 0.40
    assert _calibrated_threshold(_NamedEmbedder("allenai/specter")) == DEFAULT_MIN_SIMILARITY
    # ChainBuilder adopts the calibrated floor when none is given explicitly.
    assert ChainBuilder(embedder=_NamedEmbedder("x/all-MiniLM-L6-v2")).min_similarity == 0.40
    assert ChainBuilder(embedder=_NamedEmbedder("x/other"),
                        min_similarity=0.7).min_similarity == 0.7   # explicit wins


def test_build_coupling_index_counts_shared_refs():
    refs = {
        "A": [_ref("x1"), _ref("x2"), _ref("x3")],
        "B": [_ref("x2"), _ref("x3"), _ref("x9")],   # shares x2, x3 with A
    }
    coupling = build_coupling_index(refs)
    assert coupling["A"]["B"] == 2 and coupling["B"]["A"] == 2


def test_coupling_lifts_uncited_edge_to_medium():
    papers = _seq_papers()
    cb = ChainBuilder(embedder=SeqEmbedder(), min_similarity=0.5)
    coupling = {papers[3].uid: {papers[2].uid: 4}, papers[2].uid: {papers[3].uid: 4}}
    node = {n.title: n for n in
            cb.to_chain_nodes(cb.build(papers, coupling=coupling, coupling_min=3))}["Method 4"]
    assert node.parent_uid == papers[2].uid                 # still similarity-selected
    assert "bibliographic-coupling" in node.provenance
    assert node.confidence_tier == "Medium"                 # coupling lifts above Candidate
