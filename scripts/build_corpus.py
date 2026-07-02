"""Phase 2 tooling — resolve & cache the known-lineage gold corpus.

Reads `corpus/gold_lineages.json`, resolves each paper to a real Semantic Scholar
record (by arXiv id when we have a confident one, otherwise by title search), and
*verifies* the resolved title against the canonical one so nothing silently binds to
the wrong paper. The resolved papers are cached to `<data_dir>/corpus/papers.json`
(gitignored) so the baseline/after runs are reproducible without re-hitting the API.

Run:  ./venv/Scripts/python.exe scripts/build_corpus.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aria.config import settings                     # noqa: E402
from aria.fetchers.semantic_scholar_fetcher import SemanticScholarFetcher  # noqa: E402
from aria.models import Paper                        # noqa: E402

GOLD = REPO / "corpus" / "gold_lineages.json"
OUT_DIR = settings.data_dir / "corpus"
TITLE_MATCH_MIN = 0.5      # min token-overlap (containment) to accept a resolution
_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> Counter:
    return Counter(_WORD.findall(text.lower()))


def _title_overlap(a: str, b: str) -> float:
    """Containment of the shorter title's tokens in the longer — robust to subtitles."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    inter = sum((ta & tb).values())
    return inter / min(sum(ta.values()), sum(tb.values()))


def _author_match(want_authors: list[str], paper: Paper) -> bool:
    """True if any wanted surname appears among the paper's authors (or none wanted).

    Generic titles ("Privacy", "Theory of Superconductivity") match far too many
    records on tokens alone, so an author surname is the reliable disambiguator.
    """
    if not want_authors:
        return True
    names = " ".join(paper.authors).lower()
    return any(a.lower() in names for a in want_authors)


def _resolve(fetcher: SemanticScholarFetcher, spec: dict) -> tuple[Paper | None, str]:
    """Return (paper, note). note documents how it resolved (or why it didn't)."""
    want = spec["title"]
    authors = spec.get("authors") or []

    if spec.get("arxiv_id"):
        paper = fetcher.fetch_by_id(f"ARXIV:{spec['arxiv_id']}")
        if paper is None:
            return None, f"arXiv:{spec['arxiv_id']} did not resolve"
        ov = _title_overlap(want, paper.title)
        if ov < TITLE_MATCH_MIN:
            return None, f"arXiv title mismatch ({ov:.2f}): got {paper.title!r}"
        if not _author_match(authors, paper):
            return None, f"arXiv author mismatch: got {paper.authors[:3]}"
        return paper, f"arXiv:{spec['arxiv_id']} (title {ov:.2f})"

    # No arXiv id — search by title, then pick the best candidate that ALSO clears the
    # author gate. Iterating (not just taking the top hit) is what avoids binding a
    # generic title to a famous impostor.
    candidates = fetcher.fetch(want, max_results=10)
    best, best_ov = None, 0.0
    for c in candidates:
        ov = _title_overlap(want, c.title)
        if ov < TITLE_MATCH_MIN or not _author_match(authors, c):
            continue
        if ov > best_ov:
            best, best_ov = c, ov
    if best is None:
        return None, (f"no candidate cleared title>={TITLE_MATCH_MIN} + author gate "
                      f"({len(candidates)} seen)")
    note = f"title search (overlap {best_ov:.2f}{', author-verified' if authors else ''})"
    if best.year and abs(best.year - spec["year"]) > 25:
        note += f" [year drift {best.year} vs {spec['year']}]"
    return best, note


def main() -> int:
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    fetcher = SemanticScholarFetcher()
    keyed = "with an API key" if settings.semantic_scholar_api_key else "WITHOUT a key (slow)"
    print(f"Resolving gold corpus {keyed}; ~1.1s/request.\n")

    records, report = [], []
    for lin in gold["lineages"]:
        print(f"== {lin['id']} ==")
        for spec in lin["papers"]:
            paper, note = _resolve(fetcher, spec)
            ok = paper is not None
            mark = "OK " if ok else "!! "
            got = f"{paper.year} · {paper.title[:60]}" if ok else "UNRESOLVED"
            print(f"  {mark}{spec['key']:<12} {got}")
            report.append({"lineage": lin["id"], "key": spec["key"],
                           "resolved": ok, "note": note,
                           "want_year": spec["year"],
                           "got_year": paper.year if ok else None})
            if ok:
                records.append({
                    "lineage": lin["id"], "key": spec["key"],
                    "uid": paper.uid,
                    "paper": paper.model_dump(mode="json"),
                })
        print()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "papers.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "resolution_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    resolved = sum(r["resolved"] for r in report)
    print(f"Resolved {resolved}/{len(report)} papers -> {OUT_DIR / 'papers.json'}")
    return 0 if resolved else 1


if __name__ == "__main__":
    raise SystemExit(main())
