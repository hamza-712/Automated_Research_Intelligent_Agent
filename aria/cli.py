"""ARIA command-line entry point (Sprint 4 — Module 13, the runnable agent).

    python -m aria run "graph neural networks" "regime detection"
    python -m aria run --gemini "volatility forecasting"   # use the cloud chain
    python -m aria run --every 24 "factor models"          # re-run every 24h
    python -m aria recent                                   # show recent archive
    python -m aria digests                                  # list saved digests

Defaults to the LOCAL Gemma chain to conserve the Gemini free tier; pass --gemini
to put the cloud model first.

Scheduling: rather than ship a bespoke scheduler, ARIA leans on the OS — point
Windows Task Scheduler (or cron) at `python -m aria run "<your topics>"` once a day.
That is more robust than a long-lived Python process for a once-daily job. `--every`
is provided for quick unattended runs without touching the OS scheduler.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

from .config import settings

logger = logging.getLogger("aria.cli")

DEFAULT_SEEDS = ["gradient boosting", "time series forecasting"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aria", description="ARIA research agent.")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="run the daily agent for one or more seed topics")
    run.add_argument("seeds", nargs="*", help="seed topics (default: a sensible pair)")
    run.add_argument("--gemini", action="store_true",
                     help="prefer the cloud Gemini chain (default: local Gemma first)")
    run.add_argument("--max-summaries", type=int, default=5,
                     help="cap LLM summaries per seed (free-tier friendly)")
    run.add_argument("--max-queries", type=int, default=4,
                     help="expanded queries per seed")
    run.add_argument("--every", type=float, default=None, metavar="HOURS",
                     help="re-run every N hours instead of exiting (simple daemon)")

    sub.add_parser("recent", help="show recently archived papers")
    sub.add_parser("digests", help="list saved daily digests")

    show = sub.add_parser("show", help="render a saved digest (+ evaluation metrics)")
    show.add_argument("name", nargs="?",
                      help="digest filename or path (default: the most recent)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_parser().parse_args(argv)

    if args.command == "run":
        return _cmd_run(args)
    if args.command == "recent":
        return _cmd_recent()
    if args.command == "digests":
        return _cmd_digests()
    if args.command == "show":
        return _cmd_show(args.name)

    build_parser().print_help()
    return 1


# --------------------------------------------------------------------------- #
def _cmd_run(args: argparse.Namespace) -> int:
    from .llm import get_llm
    from .orchestrator import Orchestrator, render_digest_markdown

    seeds = list(args.seeds) or DEFAULT_SEEDS
    prefer_local = not args.gemini

    def one_pass() -> None:
        llm = get_llm(prefer_local=prefer_local)
        print("LLM chain:", " -> ".join(p.name for p in llm.providers))
        orch = Orchestrator(llm=llm, max_queries=args.max_queries,
                            max_summaries=args.max_summaries)
        try:
            for seed in seeds:
                digest = orch.run_daily(seed)
                print("\n" + render_digest_markdown(digest) + "\n")
        finally:
            orch.close()

    one_pass()
    while args.every:
        logger.info("sleeping %.1fh until next run...", args.every)
        time.sleep(args.every * 3600)
        one_pass()
    return 0


def _cmd_recent() -> int:
    from .storage import Database

    db = Database()
    papers = db.recent(limit=15)
    db.close()
    if not papers:
        print("No papers archived yet. Run: python -m aria run \"your topic\"")
        return 0
    print(f"{len(papers)} most recently archived papers:")
    for p in papers:
        print("  -", p.short())
    return 0


def _cmd_digests() -> int:
    files = _digest_files()
    if not files:
        print("No digests saved yet.")
        return 0
    print(f"{len(files)} saved digests in {settings.data_dir / 'digests'}:")
    for f in files[-20:]:
        print("  -", f.name)
    return 0


def _cmd_show(name: Optional[str]) -> int:
    import json
    from pathlib import Path

    from .evaluation import evaluate_digest
    from .models import DailyDigest
    from .orchestrator import render_digest_markdown

    if name:
        path = Path(name)
        if not path.exists():
            path = settings.data_dir / "digests" / name
    else:
        files = _digest_files()
        if not files:
            print("No digests saved yet. Run: python -m aria run \"your topic\"")
            return 0
        path = files[-1]

    if not path.exists():
        print(f"Digest not found: {path}")
        return 1

    digest = DailyDigest.model_validate_json(path.read_text(encoding="utf-8"))
    print(render_digest_markdown(digest))
    print("\n--- evaluation metrics ---")
    print(json.dumps(evaluate_digest(digest), indent=2))
    return 0


def _digest_files() -> List["Path"]:
    out_dir = settings.data_dir / "digests"
    return sorted(out_dir.glob("*.json")) if out_dir.exists() else []


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
