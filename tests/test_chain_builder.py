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

from aria.intelligence.chain_builder import ChainBuilder  # noqa: E402
from aria.models import Paper  # noqa: E402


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
