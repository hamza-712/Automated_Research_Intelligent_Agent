"""Demo — Sprint 3 end-to-end (the autonomous agent).

Runs the whole daily loop for one seed topic and prints the rendered digest:

    expand -> fetch -> archive -> find-new -> summarise -> build evolution chain
            -> compare -> DailyDigest (saved to D:/aria_data/digests/*.json)

Needs internet + an LLM. To conserve the tiny Gemini free tier (~12/day) this demo
prefers the LOCAL Gemma model — pass --gemini to use the cloud chain instead.

    python demos/demo_agent.py            # local Gemma (default, zero Gemini cost)
    python demos/demo_agent.py --gemini   # Gemini first, Gemma fallback
    python demos/demo_agent.py "topic"    # custom seed
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

from aria.evaluation import evaluate_digest
from aria.llm import get_llm
from aria.orchestrator import Orchestrator, render_digest_markdown

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    args = [a for a in sys.argv[1:]]
    prefer_local = "--gemini" not in args
    seed = next((a for a in args if not a.startswith("--")), "gradient boosting")

    # Keep the run frugal: few queries, a handful of summaries.
    llm = get_llm(prefer_local=prefer_local)
    print("LLM chain:", " -> ".join(p.name for p in llm.providers))

    orch = Orchestrator(llm=llm, max_queries=3, max_per_query=3,
                        max_summaries=3, max_compare=3)
    digest = orch.run_daily(seed)
    orch.close()

    print("\n" + "=" * 70)
    print(render_digest_markdown(digest))
    print("=" * 70)
    print(f"\nMain evolution line: {len(digest.main_path)} papers; "
          f"chain has {len(digest.chain)} nodes; "
          f"{len(digest.summaries)} summaries.")

    print("\n--- evaluation metrics ---")
    print(json.dumps(evaluate_digest(digest), indent=2))


if __name__ == "__main__":
    main()
