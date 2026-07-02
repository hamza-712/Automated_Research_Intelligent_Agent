"""Module 4b — Seen-papers memory.

A lightweight JSON-backed set of paper uids ARIA has already shown the user.
This is what makes the daily digest a *digest*: run the pipeline twice and the
second run surfaces only genuinely new work.

Kept separate from the SQLite store on purpose — the database is the full archive,
this is just the "have I told the user about this yet?" marker.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, List, Optional

from ..config import settings
from ..models import Paper

logger = logging.getLogger("aria.memory")


class SeenMemory:
    def __init__(self, path: Optional[Path] = None):
        self.path = path or settings.seen_papers_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seen: set[str] = self._load()

    def _load(self) -> set[str]:
        if self.path.exists():
            try:
                return set(json.loads(self.path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Could not read seen-papers file, starting fresh: %s", e)
        return set()

    def _save(self) -> None:
        self.path.write_text(json.dumps(sorted(self._seen)), encoding="utf-8")

    # ------------------------------------------------------------------ #
    def filter_new(self, papers: Iterable[Paper], remember: bool = True) -> List[Paper]:
        """Return only papers not seen before. If `remember`, mark them as seen."""
        papers = list(papers)  # may be a generator; we iterate twice
        new = [p for p in papers if p.uid not in self._seen]
        if remember and new:
            self._seen.update(p.uid for p in new)
            self._save()
        logger.info("memory: %d new, %d already seen", len(new), len(papers) - len(new))
        return new

    def mark_seen(self, uids: Iterable[str]) -> None:
        self._seen.update(uids)
        self._save()

    def __len__(self) -> int:
        return len(self._seen)

    def __contains__(self, uid: str) -> bool:
        return uid in self._seen

    def reset(self) -> None:
        """Forget everything (useful for tests / re-runs)."""
        self._seen.clear()
        self._save()
