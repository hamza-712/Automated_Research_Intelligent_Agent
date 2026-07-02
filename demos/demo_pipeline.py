"""Demo — Sprint 2 end-to-end (Modules 3,4,5,7,8 together).

    seed topic -> expand queries -> fetch papers -> dedupe/store/remember
                -> embed into vector store -> summarise the new ones

Needs internet + an LLM (Gemini key or local Gemma). The embedding model downloads
once (~80MB) on first run. This is the daily-digest backbone; Sprint 3 adds the
chain builder and comparison on top.

    python demos/demo_pipeline.py
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aria.config import settings
from aria.embeddings import Embedder
from aria.fetchers import ArxivFetcher, SemanticScholarFetcher, merge_dedupe
from aria.intelligence import QueryExpander, Summariser
from aria.storage import Database, SeenMemory
from aria.vector_store import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

SEED = "XGBoost"
MAX_PER_QUERY = 3
MAX_TO_SUMMARISE = 4  # keep LLM usage small for a demo


def main() -> None:
    settings.ensure_dirs()
    embedder = Embedder()
    db = Database()
    memory = SeenMemory()
    vs = VectorStore(embedder=embedder)

    # 1. expand the seed topic
    expander = QueryExpander(embedder=embedder)
    queries = expander.expand(SEED, n=3, semantic_filter=True)
    print(f"\nExpanded {SEED!r} -> {queries}")

    # 2. fetch for every query, from both sources
    batches = []
    for q in queries:
        batches.append(ArxivFetcher().fetch(q, max_results=MAX_PER_QUERY))
        batches.append(SemanticScholarFetcher().fetch(q, max_results=MAX_PER_QUERY))
    papers = merge_dedupe(*batches)
    print(f"Fetched {len(papers)} unique papers.")

    # 3. archive + embed + find the genuinely new ones
    db.save_papers(papers)
    vs.add_papers(papers)
    new = memory.filter_new(papers)
    print(f"{len(new)} new since last run.")

    # 4. summarise the new papers (capped for the demo)
    summariser = Summariser()
    to_do = new[:MAX_TO_SUMMARISE]
    print(f"\nSummarising {len(to_do)} papers...\n")
    for p in to_do:
        try:
            s = summariser.summarise(p)
            db.save_summary(p.uid, s)
            print(f"### {p.title}")
            print(f"  Problem:      {s.problem}")
            print(f"  Method:       {s.method}")
            print(f"  Results:      {s.results}")
            print(f"  Limitations:  {s.limitations}")
            print(f"  Relevance:    {s.relevance_to_client}\n")
        except Exception as e:  # noqa: BLE001
            print(f"  (skipped {p.title[:50]}: {e})")

    print(f"Vector store now holds {vs.count()} papers.")
    db.close()


if __name__ == "__main__":
    main()
