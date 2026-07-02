"""Tests for Module 2 — data models (the spine of the system)."""

from datetime import date

from aria.models import ComparisonResult, Paper, PaperSummary


def test_uid_prefers_real_identifier():
    p = Paper(title="X", url="u", doi="10.1/AbC")
    assert p.uid == "10.1/abc"  # lowercased


def test_uid_falls_back_to_title_hash_and_is_stable():
    a = Paper(title="Deep Learning for Time Series", url="u1", source="arxiv")
    b = Paper(title="deep   learning   for time series", url="u2", source="s2")
    # same title (whitespace/case-insensitive) -> same uid, so cross-source dedupe works
    assert a.uid == b.uid
    assert a.uid.startswith("title:")


def test_uid_differs_for_different_titles():
    a = Paper(title="Paper A", url="u")
    b = Paper(title="Paper B", url="u")
    assert a.uid != b.uid


def test_strip_validator_trims_whitespace():
    p = Paper(title="  Spaced  ", url="u", abstract="  hi ")
    assert p.title == "Spaced"
    assert p.abstract == "hi"


def test_year_property():
    assert Paper(title="t", url="u", published=date(2021, 5, 1)).year == 2021
    assert Paper(title="t", url="u").year is None


def test_embedding_text_combines_title_and_abstract():
    p = Paper(title="T", url="u", abstract="A")
    assert "T" in p.embedding_text() and "A" in p.embedding_text()


def test_paper_summary_roundtrip():
    s = PaperSummary(problem="p", method="m", results="r",
                     limitations="l", future_directions="f")
    assert PaperSummary.model_validate_json(s.model_dump_json()) == s


def test_comparison_result_defaults():
    c = ComparisonResult(paper_uids=["a", "b"])
    assert "problem" in c.dimensions
    assert c.rows == {}
