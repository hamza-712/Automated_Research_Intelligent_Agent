"""Demo — Module 3 (fetchers).

Pulls a few papers from arXiv and Semantic Scholar and prints them.
Needs only an internet connection (no API key).

    python demos/demo_fetchers.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aria.fetchers import ArxivFetcher, SemanticScholarFetcher, merge_dedupe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

QUERY = "XGBoost gradient boosting improvements"


def main() -> None:
    arxiv = ArxivFetcher().fetch(QUERY, max_results=3)
    s2 = SemanticScholarFetcher().fetch(QUERY, max_results=3)

    print(f"\narXiv: {len(arxiv)} papers")
    for p in arxiv:
        print("  -", p.short())

    print(f"\nSemantic Scholar: {len(s2)} papers")
    for p in s2:
        print("  -", p.short())

    merged = merge_dedupe(arxiv, s2)
    print(f"\nMerged & deduped: {len(merged)} unique papers")
    assert arxiv or s2, "Both sources returned nothing — check your connection."
    print("\nOK: fetchers returned well-formed Paper objects.")


if __name__ == "__main__":
    main()
