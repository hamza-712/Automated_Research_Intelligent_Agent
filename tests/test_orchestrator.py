"""Tests for Module 11 — the orchestrator (offline, all dependencies faked).

Exercises the full daily loop end to end without network, keys, GPU, or ChromaDB:
expand -> fetch -> archive -> find-new -> summarise -> chain -> compare -> digest.
"""

from typing import List

import pytest

pytest.importorskip("networkx")

from aria.fetchers.base import Fetcher  # noqa: E402
from aria.fetchers.semantic_scholar_fetcher import SemanticScholarFetcher  # noqa: E402
from aria.intelligence import ChainBuilder, Comparator, QueryExpander, Summariser  # noqa: E402
from aria.models import Paper, Reference  # noqa: E402
from aria.orchestrator import Orchestrator, render_digest_markdown  # noqa: E402
from aria.storage import Database, SeenMemory  # noqa: E402
from tests.helpers import FakeLLM  # noqa: E402

_GOOD_SUMMARY = {
    "problem": "p", "method": "m", "results": "r", "limitations": "l",
    "future_directions": "f", "key_contribution": "k", "relevance_to_client": "rel",
}


class FakeFetcher(Fetcher):
    name = "fake"

    def __init__(self, papers: List[Paper]):
        self._papers = papers

    def fetch(self, query: str, max_results: int = 5) -> List[Paper]:
        return list(self._papers)[:max_results]


class BoomFetcher(Fetcher):
    name = "boom"

    def fetch(self, query: str, max_results: int = 5) -> List[Paper]:
        raise RuntimeError("network down")


class FakeS2(SemanticScholarFetcher):
    """An S2 fetcher whose network calls are canned — so the citation-grounding path
    runs offline. `refs` maps the orchestrator's per-paper request id to a reference list."""
    name = "fake_s2"

    def __init__(self, papers: List[Paper], refs: dict):
        self._papers = papers
        self._refs = refs

    def fetch(self, query: str, max_results: int = 5) -> List[Paper]:
        return list(self._papers)[:max_results]

    def fetch_references(self, paper_id: str, limit: int = 1000):
        return self._refs.get(paper_id, [])


class RelevanceEmbedder:
    """Aligns anything containing 'RELEVANT' (incl. the seed) onto one axis."""

    def encode(self, texts, batch_size: int = 32):
        return [self.encode_one(t) for t in texts]

    def encode_one(self, text: str):
        return [1.0, 0.0] if "RELEVANT" in text.upper() else [0.0, 1.0]


def _orchestrator(tmp_path, sample_papers, fake_embedder, fetchers=None):
    return Orchestrator(
        embedder=fake_embedder,
        db=Database(path=tmp_path / "aria.sqlite3"),
        memory=SeenMemory(path=tmp_path / "seen.json"),
        fetchers=fetchers or [FakeFetcher(sample_papers)],
        expander=QueryExpander(
            llm=FakeLLM(structured_reply={"keywords": ["boosting trees", "ensembles"]}),
            embedder=fake_embedder,
        ),
        summariser=Summariser(llm=FakeLLM(structured_reply=_GOOD_SUMMARY)),
        comparator=Comparator(llm=FakeLLM(structured_reply={"differences": ["diff1"]})),
        chain_builder=ChainBuilder(embedder=fake_embedder, min_similarity=0.0),
        use_vector_store=False,
        digest_dir=tmp_path / "digests",
    )


def test_run_daily_produces_full_digest(tmp_path, sample_papers, fake_embedder):
    orch = _orchestrator(tmp_path, sample_papers, fake_embedder)
    d = orch.run_daily("XGBoost")

    assert d.seed == "XGBoost"
    assert d.fetched_count == len(sample_papers)
    assert d.new_count == len(sample_papers)
    assert len(d.summaries) == len(sample_papers)
    assert d.chain                                   # lineage reconstructed
    assert d.comparison is not None
    assert d.comparison.key_differences == ["diff1"]
    assert list((tmp_path / "digests").glob("*.json"))   # digest persisted to disk


def test_second_run_finds_nothing_new(tmp_path, sample_papers, fake_embedder):
    orch = _orchestrator(tmp_path, sample_papers, fake_embedder)
    orch.run_daily("XGBoost")
    second = orch.run_daily("XGBoost")
    assert second.new_count == 0
    assert second.summaries == {}


def test_cached_summaries_are_reused(tmp_path, sample_papers, fake_embedder):
    orch = _orchestrator(tmp_path, sample_papers, fake_embedder)
    orch.run_daily("XGBoost")           # summarises + stores in SQLite

    # Make papers look new again, but break the LLM: cached summaries must be reused
    # so no fresh call is needed (this is the quota-saving path).
    orch.memory.reset()
    orch.summariser.llm = FakeLLM(fail_times=99)
    d = orch.run_daily("XGBoost")
    assert len(d.summaries) == len(sample_papers)
    assert all(f"summary failed" not in n for n in d.notes)


def test_fetcher_failure_is_noted_not_fatal(tmp_path, sample_papers, fake_embedder):
    orch = _orchestrator(tmp_path, sample_papers, fake_embedder,
                         fetchers=[BoomFetcher(), FakeFetcher(sample_papers)])
    d = orch.run_daily("topic")
    assert d.fetched_count == len(sample_papers)     # healthy source still delivered
    assert any("boom" in n for n in d.notes)


def test_new_papers_ranked_by_relevance(tmp_path, fake_embedder):
    from datetime import date
    papers = [
        Paper(title="Off-topic alpha", url="u1", source="arxiv", arxiv_id="a1",
              published=date(2020, 1, 1)),
        Paper(title="A RELEVANT survey", url="u2", source="arxiv", arxiv_id="a2",
              published=date(2021, 1, 1)),
        Paper(title="Off-topic beta", url="u3", source="arxiv", arxiv_id="a3",
              published=date(2022, 1, 1)),
    ]
    orch = _orchestrator(tmp_path, papers, RelevanceEmbedder())
    d = orch.run_daily("RELEVANT topic")
    assert d.new_papers[0].title == "A RELEVANT survey"   # most seed-similar first


def test_chain_edges_verified_when_llm_present(tmp_path, sample_papers, fake_embedder):
    orch = _orchestrator(tmp_path, sample_papers, fake_embedder)
    # self.llm is only used for edge verification; give it a relation-verdict LLM.
    orch.llm = FakeLLM(structured_reply={"relation_type": "extends",
                                         "explanation": "adds a histogram split-finder",
                                         "confidence": 0.9})
    d = orch.run_daily("XGBoost")
    verified = [n for n in d.chain if n.parent_uid and "llm" in n.provenance]
    assert verified                                   # at least one edge was verified
    assert verified[0].relation_to_parent == "extends"
    assert verified[0].explanation == "adds a histogram split-finder"


def test_chain_is_citation_grounded_when_references_exist(tmp_path, sample_papers,
                                                          fake_embedder):
    # LightGBM (paper_id "s2-2") cites XGBoost (arxiv 1603.02754) substantively.
    refs = {"s2-2": [Reference(cited_paper_id=None, cited_arxiv="1603.02754",
                               cited_doi=None, is_influential=True)]}
    orch = _orchestrator(tmp_path, sample_papers, fake_embedder,
                         fetchers=[FakeS2(sample_papers, refs)])
    d = orch.run_daily("XGBoost")
    lightgbm = next(n for n in d.chain if "LightGBM" in n.title)
    assert lightgbm.parent_uid == "1603.02754"        # XGBoost, via the citation
    assert lightgbm.direction_basis == "citation"      # evidenced, not temporal
    assert "citation" in lightgbm.provenance


def test_render_digest_markdown(tmp_path, sample_papers, fake_embedder):
    orch = _orchestrator(tmp_path, sample_papers, fake_embedder)
    md = render_digest_markdown(orch.run_daily("XGBoost"))
    assert "ARIA daily digest" in md
    assert "XGBoost" in md
    assert "Research evolution chain" in md
