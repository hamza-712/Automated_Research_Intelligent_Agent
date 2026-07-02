"""Tests for Module 3 — fetchers (logic only; no real network)."""

import time
from datetime import date

import requests

from aria.fetchers.base import merge_dedupe
from aria.fetchers.semantic_scholar_fetcher import (
    Reference,
    SemanticScholarFetcher,
    _parse_date,
)
from aria.models import Paper


def test_merge_dedupe_collapses_duplicates(sample_papers):
    dup = Paper(title="XGBoost: A Scalable Tree Boosting System", url="other",
                arxiv_id="1603.02754", source="s2")  # same arxiv id as sample[0]
    merged = merge_dedupe(sample_papers, [dup])
    uids = [p.uid for p in merged]
    assert len(uids) == len(set(uids))            # no duplicates
    assert len(merged) == len(sample_papers)      # dup folded in, not added


def test_merge_dedupe_keeps_richer_record():
    poor = Paper(title="Same Paper", url="u", abstract="", citation_count=None)
    rich = Paper(title="Same Paper", url="u", abstract="long abstract", citation_count=5)
    merged = merge_dedupe([poor], [rich])
    assert len(merged) == 1
    assert merged[0].citation_count == 5


def test_parse_date_full():
    assert _parse_date("2021-06-15", 2021) == date(2021, 6, 15)


def test_parse_date_year_only():
    assert _parse_date(None, 2019) == date(2019, 1, 1)


def test_parse_date_garbage_returns_none():
    assert _parse_date("not-a-date", None) is None


def test_s2_to_paper_maps_fields():
    item = {
        "title": "Test Paper",
        "abstract": "abs",
        "authors": [{"name": "Alice"}, {"name": "Bob"}],
        "year": 2022,
        "publicationDate": "2022-03-01",
        "url": "http://s2/test",
        "externalIds": {"ArXiv": "2203.00001", "DOI": "10.1/x"},
        "paperId": "abc123",
        "citationCount": 7,
    }
    p = SemanticScholarFetcher._to_paper(item)
    assert p.title == "Test Paper"
    assert p.authors == ["Alice", "Bob"]
    assert p.arxiv_id == "2203.00001"
    assert p.doi == "10.1/x"
    assert p.citation_count == 7
    assert p.published == date(2022, 3, 1)


# --- references / citation intent ----------------------------------------- #
def test_to_reference_maps_intent_fields():
    row = {
        "intents": ["methodology"],
        "isInfluential": True,
        "contexts": ["We build on [3] to..."],
        "citedPaper": {"paperId": "p1", "title": "Prior Work",
                       "externalIds": {"ArXiv": "1601.00001", "DOI": "10.1/y"}},
    }
    ref = SemanticScholarFetcher._to_reference(row)
    assert ref.cited_paper_id == "p1"
    assert ref.cited_arxiv == "1601.00001"
    assert ref.intents == ("methodology",)
    assert ref.is_influential is True
    assert ref.is_substantive is True


def test_reference_substantive_rules():
    background = Reference(cited_paper_id="p", cited_arxiv=None, cited_doi=None,
                           intents=("background",), is_influential=False)
    method = Reference(cited_paper_id="p", cited_arxiv=None, cited_doi=None,
                       intents=("background", "methodology"), is_influential=False)
    influential = Reference(cited_paper_id="p", cited_arxiv=None, cited_doi=None,
                            intents=(), is_influential=True)
    assert background.is_substantive is False       # perfunctory background-only
    assert method.is_substantive is True            # methodology intent
    assert influential.is_substantive is True       # S2 influential flag


def test_to_reference_skips_unkeyable_row():
    assert SemanticScholarFetcher._to_reference({"citedPaper": {"title": "x"}}) is None


def test_fetch_references_parses_and_degrades(monkeypatch):
    payload = {"data": [
        {"intents": ["background"], "isInfluential": False, "contexts": [],
         "citedPaper": {"paperId": "a", "title": "A", "externalIds": {}}},
        {"citedPaper": {"title": "no id"}},                       # skipped
    ]}

    class _Resp:
        status_code = 200
        headers: dict = {}
        def raise_for_status(self): pass
        def json(self): return payload

    monkeypatch.setattr("aria.fetchers.semantic_scholar_fetcher.requests.get",
                        lambda *a, **k: _Resp())
    f = SemanticScholarFetcher(min_interval=0)
    refs = f.fetch_references("some-id")
    assert [r.cited_paper_id for r in refs] == ["a"]              # unkeyable row dropped


class _FakeResp:
    def __init__(self, status):
        self.status_code = status
        self.headers = {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return {"data": []}


def test_s2_rate_limit_spaces_requests():
    SemanticScholarFetcher._last_request_ts = 0.0   # reset shared clock
    f = SemanticScholarFetcher(min_interval=0.05)
    start = time.monotonic()
    for _ in range(3):
        f._rate_limit(f.min_interval)
    # First call doesn't wait; the next two each wait one interval -> >= 0.10s.
    assert time.monotonic() - start >= 0.09


def test_s2_retries_then_gives_up_on_429(monkeypatch):
    calls = {"n": 0}

    def fake_get(*args, **kwargs):
        calls["n"] += 1
        return _FakeResp(429)

    monkeypatch.setattr("aria.fetchers.semantic_scholar_fetcher.requests.get", fake_get)
    monkeypatch.setattr("aria.fetchers.semantic_scholar_fetcher.time.sleep", lambda s: None)

    f = SemanticScholarFetcher(max_retries=2, backoff_base=0.0, min_interval=0)
    out = f.fetch("anything", max_results=3)
    assert out == []                 # degrades gracefully, never raises
    assert calls["n"] == 3           # initial attempt + 2 retries


def test_s2_succeeds_after_transient_429(monkeypatch):
    seq = [_FakeResp(429), _FakeResp(200)]

    def fake_get(*args, **kwargs):
        return seq.pop(0)

    monkeypatch.setattr("aria.fetchers.semantic_scholar_fetcher.requests.get", fake_get)
    monkeypatch.setattr("aria.fetchers.semantic_scholar_fetcher.time.sleep", lambda s: None)

    f = SemanticScholarFetcher(max_retries=3, backoff_base=0.0, min_interval=0)
    assert f.fetch("anything", max_results=3) == []   # 200 with empty data -> []
    assert not seq                                    # both responses consumed
