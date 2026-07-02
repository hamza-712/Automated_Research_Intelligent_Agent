"""Module 19 — Evaluator questionnaire (the proposal's 3-evaluator study).

Turns a `DailyDigest` into a **rating sheet** — one item per critical summary and one per
research-chain edge — that human evaluators (or an LLM stand-in) score on 1–5 Likert scales.
It then aggregates the scores into report-ready numbers:

* per-dimension means (summary faithfulness/coverage/usefulness; edge plausibility/explanation),
* **inter-rater agreement** (fraction of rater-pair judgements within one Likert point), and
* **tier calibration** — mean edge plausibility grouped by the system's own confidence tier,
  i.e. *do humans actually trust High-tier edges more than Candidate ones?* This closes the
  loop opened by `evaluation.evaluate_tier_reliability`: the automatic metric asks whether a
  tier predicts gold correctness; this asks whether a tier predicts human trust.

Everything here is deterministic and offline (an LLM evaluator is optional and injected), so
it runs in the test suite with fakes.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Optional, Sequence

from .llm import LLMProvider
from .models import DailyDigest, EdgeRating, SummaryRating

logger = logging.getLogger("aria.questionnaire")

_SUMMARY_DIMS = ("faithfulness", "coverage", "usefulness")
_EDGE_DIMS = ("lineage_plausible", "explanation_quality")


@dataclass
class RatingItem:
    item_id: str
    kind: str                     # "summary" | "edge"
    title: str
    body: str                     # what the evaluator reads before scoring
    tier: Optional[str] = None    # confidence tier (edges only) — for tier calibration
    dims: Sequence[str] = field(default_factory=tuple)


def build_rating_sheet(digest: DailyDigest) -> List[RatingItem]:
    """One rating item per summary and per chain edge in the digest."""
    items: List[RatingItem] = []
    for p in digest.new_papers:
        s = digest.summaries.get(p.uid)
        if not s:
            continue
        body = (f"Problem: {s.problem}\nMethod: {s.method}\nDataset: {s.dataset}\n"
                f"Results: {s.results}\nLimitations: {s.limitations}\n"
                f"Future: {s.future_directions}")
        items.append(RatingItem(f"sum:{p.uid}", "summary", p.title, body, dims=_SUMMARY_DIMS))

    title_of = {n.paper_uid: n.title for n in digest.chain}
    for n in digest.chain:
        if not n.parent_uid:
            continue
        parent = title_of.get(n.parent_uid, n.parent_uid)
        body = (f"Parent: {parent}\nChild: {n.title}\n"
                f"Claimed relation: {n.relation_to_parent or 'related'}\n"
                f"Explanation: {n.explanation or '(none)'}\n"
                f"Evidence: {'+'.join(n.provenance) or 'similarity'}, "
                f"direction={n.direction_basis}, similarity={n.similarity}")
        items.append(RatingItem(f"edge:{n.paper_uid}", "edge",
                                f"{parent} → {n.title}", body,
                                tier=n.confidence_tier, dims=_EDGE_DIMS))
    return items


def render_sheet_markdown(items: Sequence[RatingItem]) -> str:
    """A human-fillable sheet: each item, its content, and blank 1–5 fields to score."""
    out = ["# ARIA evaluation sheet", "",
           "Score each item 1 (poor) – 5 (excellent). Leave a short comment where useful.", ""]
    for it in items:
        out.append(f"## [{it.kind}] {it.title}  `({it.item_id})`")
        out.append(f"```\n{it.body}\n```")
        for dim in it.dims:
            out.append(f"- {dim}: __")
        out.append("- comment: ")
        out.append("")
    return "\n".join(out)


def llm_rate_sheet(items: Sequence[RatingItem], llm: LLMProvider) -> Dict[str, dict]:
    """Have an LLM act as one evaluator — a cheap stand-in / third rater (route via Gemma).

    Best-effort: a failed item is skipped, never fatal. Returns {item_id: {dim: score}}.
    """
    ratings: Dict[str, dict] = {}
    for it in items:
        schema = SummaryRating if it.kind == "summary" else EdgeRating
        prompt = (
            "You are a critical reviewer scoring one item on 1–5 Likert scales "
            f"({', '.join(it.dims)}); 1=poor, 5=excellent. Be strict and honest — a weak or "
            "unsupported item should score low.\n\n"
            f"{it.title}\n{it.body}"
        )
        try:
            verdict = llm.generate_structured(prompt, schema)
        except Exception as e:  # noqa: BLE001
            logger.warning("LLM rating failed for %s: %s", it.item_id, e)
            continue
        ratings[it.item_id] = {d: getattr(verdict, d) for d in it.dims}
    return ratings


# --------------------------------------------------------------------------- #
@dataclass
class QuestionnaireReport:
    n_items: int
    n_evaluators: int
    dimension_means: Dict[str, float]          # per Likert dimension, across all raters
    inter_rater_agreement: float               # frac of rater-pair scores within 1 point
    tier_trust: Dict[str, float]               # mean edge plausibility by confidence tier


def aggregate_ratings(items: Sequence[RatingItem],
                      ratings_by_evaluator: Dict[str, Dict[str, dict]]) -> QuestionnaireReport:
    """Combine several evaluators' ratings into report-ready numbers."""
    evaluators = list(ratings_by_evaluator)
    item_by_id = {it.item_id: it for it in items}

    # per-dimension means across every (evaluator, item) score
    dim_scores: Dict[str, List[float]] = {}
    for scores in ratings_by_evaluator.values():
        for item_id, per_dim in scores.items():
            for dim, val in per_dim.items():
                dim_scores.setdefault(dim, []).append(val)
    dimension_means = {d: _mean(v) for d, v in dim_scores.items()}

    # inter-rater agreement: over every item/dimension, the fraction of evaluator *pairs*
    # whose scores differ by <= 1 Likert point.
    within, total = 0, 0
    for item_id in item_by_id:
        for dim in item_by_id[item_id].dims:
            vals = [ratings_by_evaluator[e][item_id][dim]
                    for e in evaluators
                    if item_id in ratings_by_evaluator[e]
                    and dim in ratings_by_evaluator[e][item_id]]
            for a, b in combinations(vals, 2):
                total += 1
                within += int(abs(a - b) <= 1)
    agreement = (within / total) if total else 1.0

    # tier calibration: mean lineage_plausible per confidence tier
    tier_vals: Dict[str, List[float]] = {}
    for e in evaluators:
        for item_id, per_dim in ratings_by_evaluator[e].items():
            it = item_by_id.get(item_id)
            if it and it.kind == "edge" and it.tier and "lineage_plausible" in per_dim:
                tier_vals.setdefault(it.tier, []).append(per_dim["lineage_plausible"])
    tier_trust = {t: _mean(v) for t, v in tier_vals.items()}

    return QuestionnaireReport(
        n_items=len(items),
        n_evaluators=len(evaluators),
        dimension_means=dimension_means,
        inter_rater_agreement=agreement,
        tier_trust=tier_trust,
    )


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0
