"""Module 3 — Paper fetchers."""

from .base import Fetcher, merge_dedupe
from .arxiv_fetcher import ArxivFetcher
from .semantic_scholar_fetcher import SemanticScholarFetcher

__all__ = ["Fetcher", "merge_dedupe", "ArxivFetcher", "SemanticScholarFetcher"]
