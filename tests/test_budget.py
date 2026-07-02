"""Tests for the Gemini free-tier budget guard (offline, file-backed)."""

from aria.llm.budget import DailyBudget


def test_counts_and_limit(tmp_path):
    b = DailyBudget(daily_limit=3, rpm=0, path=tmp_path / "usage.json")
    assert b.remaining() == 3
    assert not b.would_exceed()

    b.record()
    b.record()
    assert b.used_today() == 2
    assert b.remaining() == 1
    assert not b.would_exceed()

    b.record()
    assert b.would_exceed()      # 3/3 used -> next call must defer to Gemma
    assert b.remaining() == 0


def test_persists_across_instances(tmp_path):
    path = tmp_path / "usage.json"
    DailyBudget(daily_limit=5, rpm=0, path=path).record()
    # A fresh process (the daily job) must still see today's count.
    assert DailyBudget(daily_limit=5, rpm=0, path=path).used_today() == 1


def test_zero_limit_is_unlimited(tmp_path):
    b = DailyBudget(daily_limit=0, rpm=0, path=tmp_path / "usage.json")
    b.record()
    assert not b.would_exceed()
    assert b.remaining() > 1000


def test_throttle_is_noop_without_rpm(tmp_path):
    # rpm=0 disables spacing; the call must return immediately and never raise.
    DailyBudget(daily_limit=5, rpm=0, path=tmp_path / "usage.json").throttle()


def test_corrupt_usage_file_resets(tmp_path):
    path = tmp_path / "usage.json"
    path.write_text("not json", encoding="utf-8")
    b = DailyBudget(daily_limit=5, rpm=0, path=path)
    assert b.used_today() == 0     # unreadable file -> start fresh, don't crash
