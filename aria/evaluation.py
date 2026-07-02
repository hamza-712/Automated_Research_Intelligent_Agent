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


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest common subsequence of two token lists (DP, O(len a * len b))."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if x == y else max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def rougeL(candidate: str, reference: str) -> Dict[str, float]:
    """ROUGE-L: precision/recall/F1 from the longest common *subsequence* of the tokens.

    The proposal specifies ROUGE-L; unlike ROUGE-1 it rewards preserved word *order*, so it
    is a slightly stricter proxy for faithfulness (paraphrase that keeps the source's flow
    scores higher than a bag-of-words match)."""
    cand, ref = _tokens(candidate), _tokens(reference)
    if not cand or not ref:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    lcs = _lcs_length(cand, ref)
    precision = lcs / len(cand)
    recall = lcs / len(ref)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


# --------------------------------------------------------------------------- #
@dataclass
class SummaryEval:
    n: int
    dimension_coverage: float          # mean fraction of the 6 dimensions filled
    abstract_overlap: float            # mean ROUGE-1 F1 vs the source abstract
    abstract_overlap_rougeL: float     # mean ROUGE-L F1 (order-sensitive, proposal metric)
    avg_words_per_dimension: float


@dataclass
class GoldChainEval:
    """How well a built chain reconstructs a *known* lineage (Phase 2 validation).

    Ground truth is a `gold_parent` map (child_uid -> its true parent_uid, or None for a
    lineage founder). All metrics are computed only over papers that appear in both the
    chain and the gold map, so unresolved/missing papers don't distort the score.
    """
    n_scored: int                  # papers judged (present in both chain and gold)
    parent_accuracy: float         # fraction of non-root papers whose parent is exactly right
    lineage_accuracy: float        # fraction whose predicted parent is in the correct lineage
    edge_precision: float          # predicted edges that are true gold edges
    edge_recall: float             # gold edges the chain recovered
    edge_f1: float
    root_accuracy: float           # gold founders correctly left parentless


def evaluate_chain_vs_gold(chain: Sequence[ChainNode],
                           gold_parent: Dict[str, Optional[str]],
                           lineage_of: Optional[Dict[str, str]] = None) -> GoldChainEval:
    """Score a built chain against a hand-labelled lineage.

    `gold_parent`: child_uid -> true parent_uid (None => lineage founder / root).
    `lineage_of`:  uid -> lineage id, used for the softer `lineage_accuracy` (did we at
    least stay within the right family, even if the exact parent is wrong?).
    """
    pred_parent = {n.paper_uid: n.parent_uid for n in chain}
    # Judge only papers present in both the prediction and the gold set.
    scored = [uid for uid in gold_parent if uid in pred_parent]

    non_root = [uid for uid in scored if gold_parent[uid]]
    roots = [uid for uid in scored if not gold_parent[uid]]

    parent_correct = sum(pred_parent[uid] == gold_parent[uid] for uid in non_root)
    if lineage_of is not None:
        lineage_correct = sum(
            pred_parent[uid] is not None
            and lineage_of.get(pred_parent[uid]) == lineage_of.get(uid)
            for uid in non_root
        )
    else:
        lineage_correct = parent_correct
    root_correct = sum(pred_parent[uid] is None for uid in roots)

    gold_edges = {(gold_parent[uid], uid) for uid in non_root}
    pred_edges = {(pred_parent[uid], uid) for uid in scored if pred_parent[uid]}
    hits = len(pred_edges & gold_edges)
    precision = hits / len(pred_edges) if pred_edges else 0.0
    recall = hits / len(gold_edges) if gold_edges else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    return GoldChainEval(
        n_scored=len(scored),
        parent_accuracy=(parent_correct / len(non_root)) if non_root else 0.0,
        lineage_accuracy=(lineage_correct / len(non_root)) if non_root else 0.0,
        edge_precision=precision,
        edge_recall=recall,
        edge_f1=f1,
        root_accuracy=(root_correct / len(roots)) if roots else 1.0,
    )


def evaluate_tier_reliability(chain: Sequence[ChainNode],
                              gold_parent: Dict[str, Optional[str]]
                              ) -> Dict[str, Dict[str, float]]:
    """Per-confidence-tier precision of the *drawn* edges against the gold lineage.

    For every edge the chain draws whose child is in the gold set, an edge is 'correct' iff it
    points to the gold parent (an edge drawn from a gold *root* is always wrong). Grouping by
    tier answers the calibration question the confidence scores exist to answer: does **High**
    really beat **Medium** beats **Candidate**? A tier system that doesn't separate correct
    from incorrect edges is decoration, not evidence.
    """
    buckets: Dict[str, List[int]] = {}
    for node in chain:
        if node.parent_uid is None or node.paper_uid not in gold_parent:
            continue
        tier = node.confidence_tier or "Weak"
        correct = int(gold_parent[node.paper_uid] == node.parent_uid)
        buckets.setdefault(tier, []).append(correct)

    return {
        tier: {"n": len(hits), "correct": sum(hits), "precision": _mean(hits)}
        for tier, hits in buckets.items()
    }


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
    overlap_l: List[float] = []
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
            overlap_l.append(rougeL(text, paper.abstract)["f1"])

    return SummaryEval(
        n=len(summaries),
        dimension_coverage=_mean(coverage),
        abstract_overlap=_mean(overlap),
        abstract_overlap_rougeL=_mean(overlap_l),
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
