"""Demo — Modules 3 + 4 (the Sprint 1 milestone).

fetch -> save to SQLite -> filter through seen-memory.

Run it TWICE:
    python demos/demo_ingestion.py     # first run: N new papers
    python demos/demo_ingestion.py     # second run: 0 new papers (memory works)
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aria.config import settings
from aria.fetchers import ArxivFetcher, SemanticScholarFetcher, merge_dedupe
from aria.storage import Database, SeenMemory

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

QUERIES = ["XGBoost improvements", "time series forecasting transformer"]


def main() -> None:
    settings.ensure_dirs()
    db = Database()
    memory = SeenMemory()

    all_papers = []
    for q in QUERIES:
        all_papers.append(ArxivFetcher().fetch(q, max_results=3))
        all_papers.append(SemanticScholarFetcher().fetch(q, max_results=3))
    papers = merge_dedupe(*all_papers)
    print(f"\nFetched {len(papers)} unique papers across {len(QUERIES)} queries.")

    inserted = db.save_papers(papers)
    print(f"SQLite: {inserted} newly archived, {db.count()} total in database.")

    new = memory.filter_new(papers)
    print(f"\n=== TODAY'S NEW PAPERS: {len(new)} (memory holds {len(memory)} uids) ===")
    for p in new:
        print("  *", p.short())
    if not new:
        print("  (nothing new — run #2 confirms the memory dedupe is working)")

    db.close()


if __name__ == "__main__":
    main()
