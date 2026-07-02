"""Gemini free-tier budget guard.

The Gemini free tier is tight: ~5 requests/minute and ~12 requests/day. Reacting
to a 429 *after* the fact wastes a call and a daily run; this guards proactively so
ARIA switches to local Gemma *before* the limit, spending the scarce cloud calls on
the work that benefits most from the stronger model.

Two limits, two mechanisms:
  * Daily budget — a count persisted to one JSON file on the D drive, keyed by date,
    so it survives process restarts (the daily pipeline is a fresh process each run).
    When the budget is reached, the provider raises QuotaExceededError and the
    fallback chain demotes Gemini to Gemma for the rest of the run.
  * Requests-per-minute — a process-local minimum gap between calls (60 / rpm) so a
    burst of calls doesn't trip the per-minute limit.

State is intentionally simple and inspectable; concurrency is not a concern for a
single-user daily job.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import date
from pathlib import Path
from typing import Optional

from ..config import settings

logger = logging.getLogger("aria.llm.budget")


class DailyBudget:
    def __init__(self, daily_limit: Optional[int] = None, rpm: Optional[int] = None,
                 path: Optional[Path] = None):
        self.daily_limit = settings.gemini_daily_budget if daily_limit is None else daily_limit
        self.rpm = settings.gemini_rpm if rpm is None else rpm
        self.path = path or settings.gemini_usage_path
        self._lock = threading.Lock()
        self._last_call_ts: float = 0.0

    # ------------------------------------------------------------------ #
    def used_today(self) -> int:
        day, count = self._read()
        return count if day == date.today().isoformat() else 0

    def remaining(self) -> int:
        if self.daily_limit <= 0:  # 0 / negative means "no daily cap"
            return 1_000_000
        return max(0, self.daily_limit - self.used_today())

    def would_exceed(self) -> bool:
        """True if making one more call today would breach the daily limit."""
        return self.remaining() <= 0

    def record(self) -> int:
        """Count one successful Gemini call against today's budget; return new total."""
        with self._lock:
            day = date.today().isoformat()
            stored_day, count = self._read()
            count = count + 1 if stored_day == day else 1
            self._write(day, count)
            return count

    def throttle(self) -> None:
        """Sleep just enough to keep under the per-minute limit."""
        if self.rpm <= 0:
            return
        min_gap = 60.0 / self.rpm
        with self._lock:
            now = time.monotonic()
            wait = self._last_call_ts + min_gap - now
            if wait > 0:
                logger.info("Gemini rpm guard: waiting %.1fs to stay under %d/min", wait, self.rpm)
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    # ------------------------------------------------------------------ #
    def _read(self) -> tuple[str, int]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return str(data.get("date", "")), int(data.get("count", 0))
        except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError):
            return "", 0

    def _write(self, day: str, count: int) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"date": day, "count": count}), encoding="utf-8")
        except OSError as e:
            logger.warning("Could not persist Gemini usage (%s); budget is process-local this run.", e)
