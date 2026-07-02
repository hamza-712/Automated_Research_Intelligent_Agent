"""Module 3b — Semantic Scholar fetcher.

Uses the free Graph API. Works without a key (lower rate limit); pass one via
SEMANTIC_SCHOLAR_API_KEY in .env to raise the limit. Semantic Scholar adds
citation counts, which we later use both for ranking and for chain building.

Rate limiting: the *unauthenticated* endpoint shares a small global pool and 429s
readily — especially once the orchestrator fans a query expansion out to many
queries. So requests retry with exponential backoff and honour the server's
`Retry-After` header. After the retry budget is spent the fetcher degrades
gracefully (returns []) rather than sinking the daily run; an API key (when one is
configured) both raises the limit and makes these retries rarely necessary.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from datetime import date
from typing import List, Optional

import requests

from ..config import settings
from ..models import Paper, Reference
from .base import Fetcher

logger = logging.getLogger("aria.fetch.s2")

_API = "https://api.semanticscholar.org/graph/v1/paper/search"
_PAPER = "https://api.semanticscholar.org/graph/v1/paper/{id}"
_REFERENCES = "https://api.semanticscholar.org/graph/v1/paper/{id}/references"
_FIELDS = "title,abstract,authors,year,publicationDate,url,externalIds,citationCount"
# For references we need the citation *intent* (S2's SciCite-trained background/method/
# result classifier), the influential-citation flag, and the citing sentence(s) — these
# are exactly the signals that separate a substantive citation from a perfunctory one.
_REF_FIELDS = "intents,isInfluential,contexts,citedPaper.paperId,citedPaper.title,citedPaper.externalIds"
_RETRYABLE = (429, 500, 502, 503, 504)

# `Reference` now lives in aria.models (shared schema); re-exported here for callers/tests
# that import it from the fetcher.
__all__ = ["SemanticScholarFetcher", "Reference"]


class SemanticScholarFetcher(Fetcher):
    name = "semantic_scholar"

    # The 1 req/sec limit is cumulative across the whole key, so the pacing clock is
    # shared by every fetcher instance in the process, not per-instance.
    _rate_lock = threading.Lock()
    _last_request_ts: float = 0.0

    def __init__(self, timeout: int = 20, max_retries: int = 3, backoff_base: float = 1.5,
                 min_interval: Optional[float] = None):
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base  # seconds; grows as base * 2**attempt
        self.min_interval = settings.s2_min_interval if min_interval is None else min_interval
        self.headers = {}
        if settings.semantic_scholar_api_key:
            self.headers["x-api-key"] = settings.semantic_scholar_api_key

    @classmethod
    def _rate_limit(cls, min_interval: float) -> None:
        """Block until at least `min_interval`s have passed since the last request."""
        if min_interval <= 0:
            return
        with cls._rate_lock:
            wait = cls._last_request_ts + min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            cls._last_request_ts = time.monotonic()

    def fetch(self, query: str, max_results: int = 5) -> List[Paper]:
        params = {"query": query, "limit": max_results, "fields": _FIELDS}
        resp = self._get_with_retry(_API, params, query)
        if resp is None:
            return []

        data = resp.json().get("data", []) or []
        papers: List[Paper] = []
        for item in data:
            try:
                papers.append(self._to_paper(item))
            except Exception as e:  # noqa: BLE001
                logger.warning("Skipped an S2 record: %s", e)

        logger.info("Semantic Scholar returned %d papers for %r", len(papers), query)
        return papers

    def fetch_by_id(self, paper_id: str) -> Optional[Paper]:
        """Fetch one specific paper by an S2-resolvable id.

        `paper_id` may be a raw S2 paperId or a typed id such as `ARXIV:1603.02754`,
        `DOI:10.1145/...`, or `CorpusId:12345`. Used to pull *known* papers (e.g. the
        gold-lineage corpus) rather than search hits. Returns None on failure so a
        missing paper never sinks a batch.
        """
        url = _PAPER.format(id=paper_id)
        resp = self._get_with_retry(url, {"fields": _FIELDS}, paper_id)
        if resp is None:
            return None
        try:
            return self._to_paper(resp.json())
        except Exception as e:  # noqa: BLE001
            logger.warning("Could not parse S2 paper %r: %s", paper_id, e)
            return None

    def fetch_references(self, paper_id: str, limit: int = 1000) -> List[Reference]:
        """Fetch the papers `paper_id` cites, with citation intent/influence/context.

        Returns [] on failure so a missing reference list never sinks chain building —
        the chain simply falls back to similarity for that paper.
        """
        url = _REFERENCES.format(id=paper_id)
        resp = self._get_with_retry(url, {"fields": _REF_FIELDS, "limit": limit}, paper_id)
        if resp is None:
            return []
        rows = resp.json().get("data", []) or []
        refs: List[Reference] = []
        for row in rows:
            try:
                ref = self._to_reference(row)
            except Exception as e:  # noqa: BLE001
                logger.warning("Skipped an S2 reference of %r: %s", paper_id, e)
                continue
            if ref is not None:
                refs.append(ref)
        logger.info("S2: %d references parsed for %s", len(refs), paper_id)
        return refs

    @staticmethod
    def _to_reference(row: dict) -> Optional[Reference]:
        cited = row.get("citedPaper") or {}
        if not cited.get("paperId") and not (cited.get("externalIds") or {}):
            return None                       # nothing we can key on
        ext = cited.get("externalIds") or {}
        return Reference(
            cited_paper_id=cited.get("paperId"),
            cited_arxiv=ext.get("ArXiv"),
            cited_doi=ext.get("DOI"),
            cited_title=cited.get("title") or "",
            intents=tuple(row.get("intents") or ()),
            is_influential=bool(row.get("isInfluential")),
            contexts=tuple(row.get("contexts") or ()),
        )

    # ------------------------------------------------------------------ #
    def _get_with_retry(self, url: str, params: dict, ctx: str) -> Optional[requests.Response]:
        """GET with exponential backoff on rate-limit/5xx. Returns None on give-up."""
        for attempt in range(self.max_retries + 1):
            try:
                self._rate_limit(self.min_interval)  # stay under 1 req/sec
                resp = requests.get(url, params=params, headers=self.headers,
                                    timeout=self.timeout)
                if resp.status_code in _RETRYABLE and attempt < self.max_retries:
                    wait = self._retry_wait(resp, attempt)
                    logger.info("S2 %s for %r — retrying in %.1fs (attempt %d/%d)",
                                resp.status_code, ctx, wait, attempt + 1, self.max_retries)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp
            except requests.RequestException as e:
                # Connection-level error: retry a couple of times, then give up.
                if attempt < self.max_retries:
                    wait = self.backoff_base * (2 ** attempt)
                    logger.info("S2 request error for %r (%s) — retrying in %.1fs",
                                ctx, e, wait)
                    time.sleep(wait)
                    continue
                logger.warning("Semantic Scholar request failed for %r: %s", ctx, e)
                return None
        return None

    def _retry_wait(self, resp: requests.Response, attempt: int) -> float:
        """Backoff seconds: honour Retry-After if present, else exponential + jitter."""
        retry_after = resp.headers.get("Retry-After")
        if retry_after:
            try:
                return float(retry_after)
            except ValueError:
                pass
        return self.backoff_base * (2 ** attempt) + random.uniform(0, 0.5)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_paper(item: dict) -> Paper:
        ext = item.get("externalIds") or {}
        return Paper(
            title=item.get("title") or "",
            authors=[a.get("name", "") for a in (item.get("authors") or [])],
            abstract=item.get("abstract") or "",
            url=item.get("url") or "",
            source="semantic_scholar",
            published=_parse_date(item.get("publicationDate"), item.get("year")),
            arxiv_id=ext.get("ArXiv"),
            doi=ext.get("DOI"),
            paper_id=item.get("paperId"),
            citation_count=item.get("citationCount"),
        )


def _parse_date(pub_date: Optional[str], year: Optional[int]) -> Optional[date]:
    if pub_date:
        try:
            y, m, d = (int(x) for x in pub_date.split("-"))
            return date(y, m, d)
        except (ValueError, AttributeError):
            pass
    if year:
        try:
            return date(int(year), 1, 1)
        except (ValueError, TypeError):
            pass
    return None
