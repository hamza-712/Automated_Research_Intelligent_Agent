"""Tests for Module 4 — SQLite store + seen-papers memory (using temp paths)."""

from aria.models import PaperSummary
from aria.storage.database import Database
from aria.storage.memory import SeenMemory


def test_database_insert_and_dedupe(tmp_path, sample_papers):
    db = Database(path=tmp_path / "t.sqlite3")
    inserted = db.save_papers(sample_papers)
    assert inserted == len(sample_papers)
    assert db.count() == len(sample_papers)

    # re-saving the same papers inserts nothing new
    assert db.save_papers(sample_papers) == 0
    assert db.count() == len(sample_papers)
    db.close()


def test_database_roundtrip_paper(tmp_path, sample_papers):
    db = Database(path=tmp_path / "t.sqlite3")
    db.save_papers(sample_papers)
    got = db.get_paper(sample_papers[0].uid)
    assert got is not None
    assert got.title == sample_papers[0].title
    assert got.citation_count == sample_papers[0].citation_count
    db.close()


def test_database_summary_roundtrip(tmp_path, sample_papers):
    db = Database(path=tmp_path / "t.sqlite3")
    db.save_papers(sample_papers)
    uid = sample_papers[0].uid
    summary = PaperSummary(problem="p", method="m", results="r",
                           limitations="l", future_directions="f")
    db.save_summary(uid, summary)
    assert db.get_summary(uid) == summary
    db.close()


def test_seen_memory_filters_new_then_remembers(tmp_path, sample_papers):
    mem = SeenMemory(path=tmp_path / "seen.json")
    first = mem.filter_new(sample_papers)
    assert len(first) == len(sample_papers)      # all new the first time
    second = mem.filter_new(sample_papers)
    assert second == []                           # nothing new the second time
    assert len(mem) == len(sample_papers)


def test_seen_memory_persists_across_instances(tmp_path, sample_papers):
    path = tmp_path / "seen.json"
    SeenMemory(path=path).filter_new(sample_papers)
    # new instance reads the same file
    assert SeenMemory(path=path).filter_new(sample_papers) == []


def test_seen_memory_reset(tmp_path, sample_papers):
    mem = SeenMemory(path=tmp_path / "seen.json")
    mem.filter_new(sample_papers)
    mem.reset()
    assert len(mem) == 0
    assert len(mem.filter_new(sample_papers)) == len(sample_papers)
