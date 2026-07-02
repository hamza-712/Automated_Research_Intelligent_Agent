"""Module 14 — Evaluation harness.

Turns a run's output into quantitative metrics for the report's "testing &
validation" section. Everything here is deterministic and dependency-free (a small
pure-Python ROUGE-1), so it runs in the offline test suite and can be re-run on any
stored `DailyDigest`.

Two families of metric:

* **Summary quality** — dimension coverage (are all critical dimensions filled?),
  abstract grounding (ROUGE-1 overlap between the summary and the source abstract,
  a proxy for faithfulness vs hallucination), and conciseness (words per dimension).
* **Chain quality** — temporal consistency (do edges respect time? should be ~1.0 by
  construction, so this validates the invariant), mean edge similarity (how strong the
  links are), connectivity (how much of the set forms lineages rather than singletons),
  and shape (roots, edges, longest line).

These are *automatic* proxies. The proposal's human/LLM faithfulness rating by three
evaluators sits on top of `abstract_overlap` — the harness gives the objective layer.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from .models import ChainNode, DailyDigest, Paper, PaperSummary

_SUMMARY_DIMENSIONS = ["problem", "method", "dataset", "results",
                       "limitations", "future_directions"]
_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def rouge1(candidate: str, reference: str) -> Dict[str, float]:
    """Unigram precision/recall/F1 between two texts (lightweight ROUGE-1)."""
    cand, ref = _tokens(candidate), _tokens(reference)
    if not cand or not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    overlap = sum((Counter(cand) & Counter(ref)).values())
    precision = overlap / len(cand)
    recall = overlap / len(ref)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


# --------------------------------------------------------------------------- #
@dataclass
class SummaryEval:
    n: int
    dimension_coverage: float      # mean fraction of the 5 dimensions filled
    abstract_overlap: float        # mean ROUGE-1 F1 vs the source abstract
    avg_words_per_dimension: float


@dataclass
class ChainEval:
    n_nodes: int
    n_edges: int
    n_roots: int
    temporal_consistency: float    # fraction of datable edges with parent_year <= child_year
    mean_edge_similarity: float
    connectivity: float            # fraction of nodes that sit on some edge
    longest_line: int              # nodes on the longest evolutionary path


def evaluate_summaries(papers: Sequence[Paper],
                       summaries: Dict[str, PaperSummary]) -> SummaryEval:
    by_uid = {p.uid: p for p in papers}
    coverage: List[float] = []
    overlap: List[float] = []
    words: List[float] = []

    for uid, summary in summaries.items():
        fields = [(getattr(summary, dim, "") or "").strip() for dim in _SUMMARY_DIMENSIONS]
        filled = [f for f in fields if f and f != "—"]
        coverage.append(len(filled) / len(_SUMMARY_DIMENSIONS))

        text = " ".join(fields)
        words.append(len(_tokens(text)) / len(_SUMMARY_DIMENSIONS))

        paper = by_uid.get(uid)
        if paper and paper.abstract.strip():
            overlap.append(rouge1(text, paper.abstract)["f1"])

    return SummaryEval(
        n=len(summaries),
        dimension_coverage=_mean(coverage),
        abstract_overlap=_mean(overlap),
        avg_words_per_dimension=_mean(words),
    )


def evaluate_chain(chain: Sequence[ChainNode]) -> ChainEval:
    year = {n.paper_uid: n.year for n in chain}
    edges = [n for n in chain if n.parent_uid]
    n_nodes = len(chain)

    checked = consistent = 0
    for node in edges:
        parent_year, child_year = year.get(node.parent_uid), node.year
        if parent_year is not None and child_year is not None:
            checked += 1
            consistent += int(parent_year <= child_year)

    sims = [n.similarity for n in edges if n.similarity is not None]
    on_edge = {n.paper_uid for n in edges} | {n.parent_uid for n in edges}

    return ChainEval(
        n_nodes=n_nodes,
        n_edges=len(edges),
        n_roots=sum(1 for n in chain if not n.parent_uid),
        temporal_consistency=(consistent / checked) if checked else 1.0,
        mean_edge_similarity=_mean(sims),
        connectivity=(len(on_edge) / n_nodes) if n_nodes else 0.0,
        longest_line=_longest_line(chain),
    )


def evaluate_digest(digest: DailyDigest) -> Dict[str, object]:
    """Report-ready metrics for one daily run."""
    summary_eval = evaluate_summaries(digest.new_papers, digest.summaries)
    chain_eval = evaluate_chain(digest.chain)
    return {
        "seed": digest.seed,
        "fetched": digest.fetched_count,
        "new": digest.new_count,
        "summarised": len(digest.summaries),
        "summary": asdict(summary_eval),
        "chain": asdict(chain_eval),
        "notes": len(digest.notes),
    }


# --------------------------------------------------------------------------- #
def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _longest_line(chain: Sequence[ChainNode]) -> int:
    """Longest root-to-leaf path (in nodes) across the forest of ChainNodes."""
    children: Dict[Optional[str], List[str]] = {}
    for node in chain:
        children.setdefault(node.parent_uid, []).append(node.paper_uid)

    def depth(uid: Optional[str]) -> int:
        kids = children.get(uid, [])
        return 0 if not kids else 1 + max(depth(k) for k in kids)

    return depth(None)  # depth from the virtual root above all real roots
