"""Module 3a — arXiv fetcher.

Wraps the `arxiv` library and returns normalised `Paper` objects sorted by
submission date (newest first), which is what a daily monitor wants.
"""

from __future__ import annotations

import logging
from typing import List

from ..models import Paper
from .base import Fetcher

logger = logging.getLogger("aria.fetch.arxiv")


class ArxivFetcher(Fetcher):
    name = "arxiv"

    def fetch(self, query: str, max_results: int = 5) -> List[Paper]:
        import arxiv  # imported lazily so the package import never fails

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate,
        )

        papers: List[Paper] = []
        try:
            client = arxiv.Client()
            results = client.results(search)
        except AttributeError:
            # Older arxiv versions expose Search.results() directly.
            results = search.results()

        for r in results:
            try:
                papers.append(
                    Paper(
                        title=r.title,
                        authors=[a.name for a in r.authors],
                        abstract=r.summary,
                        url=r.entry_id,
                        source=self.name,
                        published=r.published.date() if r.published else None,
                        arxiv_id=r.get_short_id() if hasattr(r, "get_short_id") else None,
                        doi=getattr(r, "doi", None),
                    )
                )
            except Exception as e:  # noqa: BLE001 - skip a bad record, keep the rest
                logger.warning("Skipped an arXiv record: %s", e)

        logger.info("arXiv returned %d papers for %r", len(papers), query)
        return papers
