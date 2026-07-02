"""Module 10 — Comparative-analysis framework.

Lays a set of papers side by side across fixed dimensions (problem, method, results,
limitations, future directions) and then synthesises what actually distinguishes
them. The fixed dimensions are exactly the ones the summariser produces, which is
the point: because every summary shares a shape, a comparison is a cheap re-shaping
of work already done — no per-paper LLM call here.

The one piece that genuinely needs reasoning is "what are the key differences?". That
is a *single* structured LLM call over the assembled table, and it degrades to an
empty list if the LLM is unavailable or out of budget — so a comparison table is
always produced even when the cloud quota is gone.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from ..llm import LLMProvider, get_llm
from ..models import ComparisonResult, Paper, PaperSummary

logger = logging.getLogger("aria.intel.compare")

# Comparison dimension -> the PaperSummary field it reads from. Keeping these in
# lock-step with the summariser is what makes the table free to build.
_DIMENSION_FIELDS = {
    "problem": "problem",
    "method": "method",
    "dataset": "dataset",
    "results": "results",
    "limitations": "limitations",
    "future_directions": "future_directions",
}
_DEFAULT_DIMENSIONS = list(_DIMENSION_FIELDS.keys())


class _Differences(BaseModel):
    """Schema for the synthesis call."""
    differences: List[str] = Field(default_factory=list)


class Comparator:
    def __init__(self, llm: Optional[LLMProvider] = None):
        self._llm = llm  # resolved lazily so construction never forces an LLM

    def _get_llm(self) -> Optional[LLMProvider]:
        if self._llm is None:
            try:
                self._llm = get_llm()
            except Exception as e:  # noqa: BLE001 - comparison still works table-only
                logger.info("No LLM for comparison synthesis (%s); table-only.", e)
        return self._llm

    # ------------------------------------------------------------------ #
    def compare(self, papers: Sequence[Paper], summaries: Dict[str, PaperSummary],
                dimensions: Optional[List[str]] = None, synthesise: bool = True) -> ComparisonResult:
        """Compare the papers that have a summary across `dimensions`."""
        dimensions = dimensions or _DEFAULT_DIMENSIONS
        usable = [p for p in papers if p.uid in summaries]
        if len(usable) < 2:
            logger.info("comparison needs >=2 summarised papers; got %d.", len(usable))

        rows: Dict[str, Dict[str, str]] = {}
        for p in usable:
            s = summaries[p.uid]
            rows[p.uid] = {
                dim: (getattr(s, _DIMENSION_FIELDS[dim], "") or "—").strip()
                for dim in dimensions
            }

        key_differences: List[str] = []
        if synthesise and len(usable) >= 2:
            key_differences = self._synthesise(usable, summaries, dimensions)

        return ComparisonResult(
            paper_uids=[p.uid for p in usable],
            dimensions=dimensions,
            rows=rows,
            key_differences=key_differences,
        )

    # ------------------------------------------------------------------ #
    def _synthesise(self, papers: Sequence[Paper], summaries: Dict[str, PaperSummary],
                    dimensions: List[str]) -> List[str]:
        llm = self._get_llm()
        if llm is None:
            return []
        table = "\n\n".join(
            f"Paper {i+1}: {p.title}\n" + "\n".join(
                f"  {dim}: {getattr(summaries[p.uid], _DIMENSION_FIELDS[dim], '')}"
                for dim in dimensions
            )
            for i, p in enumerate(papers)
        )
        prompt = (
            "You are comparing research papers for a quantitative finance researcher. "
            "Given the structured summaries below, list the most important DIFFERENCES "
            "between the papers — contrasts in method, data, results, assumptions, or "
            "applicability. Be specific and concrete; do not just restate each summary.\n\n"
            f"{table}"
        )
        try:
            result = llm.generate_structured(prompt, _Differences)
            return [d.strip() for d in result.differences if d.strip()]
        except Exception as e:  # noqa: BLE001 - synthesis is best-effort
            logger.warning("Comparison synthesis failed (%s); returning table only.", e)
            return []

    # ------------------------------------------------------------------ #
    def render_markdown(self, result: ComparisonResult, papers: Sequence[Paper]) -> str:
        """Render the comparison as a markdown table + key-differences list."""
        titles = {p.uid: p.title for p in papers}
        cols = result.paper_uids
        if not cols:
            return "_No papers to compare._"

        def short(uid: str) -> str:
            t = titles.get(uid, uid)
            return (t[:40] + "…") if len(t) > 41 else t

        header = "| Dimension | " + " | ".join(f"P{i+1}" for i in range(len(cols))) + " |"
        sep = "|" + "---|" * (len(cols) + 1)
        lines = [header, sep]
        for dim in result.dimensions:
            cells = [_cell(result.rows.get(uid, {}).get(dim, "—")) for uid in cols]
            lines.append(f"| **{dim}** | " + " | ".join(cells) + " |")

        legend = "\n".join(f"- **P{i+1}**: {short(uid)}" for i, uid in enumerate(cols))
        out = [f"_Comparing {len(cols)} papers._", "", *lines, "", legend]
        if result.key_differences:
            out += ["", "**Key differences:**", *[f"- {d}" for d in result.key_differences]]
        return "\n".join(out)


def _cell(text: str, width: int = 90) -> str:
    text = " ".join(text.split())  # collapse whitespace/newlines for table safety
    text = text.replace("|", "\\|")
    return (text[:width] + "…") if len(text) > width else text
