"""Module 3 — Fetcher interface.

Every source implements `Fetcher.fetch(...)` and returns a list of normalised
`Paper` objects. This keeps the rest of ARIA source-agnostic: the orchestrator
just asks each fetcher for papers and merges the results.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List

from ..models import Paper

logger = logging.getLogger("aria.fetch")


class Fetcher(ABC):
    name: str = "base"

    @abstractmethod
    def fetch(self, query: str, max_results: int = 5) -> List[Paper]:
        """Return up to `max_results` recent papers matching `query`."""
        raise NotImplementedError


def merge_dedupe(*paper_lists: List[Paper]) -> List[Paper]:
    """Merge results from several fetchers, removing duplicates by `Paper.uid`.

    When the same paper appears twice, the one with more metadata wins
    (prefers a citation_count, then a longer abstract).
    """
    best: dict[str, Paper] = {}
    for plist in paper_lists:
        for p in plist:
            existing = best.get(p.uid)
            if existing is None or _richer(p, existing):
                best[p.uid] = p
    return list(best.values())


def _richer(a: Paper, b: Paper) -> bool:
    score = lambda p: (p.citation_count or -1, len(p.abstract))  # noqa: E731
    return score(a) > score(b)
