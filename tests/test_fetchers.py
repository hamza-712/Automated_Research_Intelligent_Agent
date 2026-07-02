"""Tests for Module 3 — fetchers (logic only; no real network)."""

import time
from datetime import date

import requests

from aria.fetchers.base import merge_dedupe
from aria.fetchers.semantic_scholar_fetcher import SemanticScholarFetcher, _parse_date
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
