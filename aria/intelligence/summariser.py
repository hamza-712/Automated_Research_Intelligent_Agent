"""Module 8 — Critical summariser.

Turns a `Paper` into a structured `PaperSummary` with fixed dimensions:
problem, method, results, limitations, future_directions (+ key contribution and
relevance to the client). Fixed dimensions are deliberate — they make summaries
comparable across papers, which is exactly what the comparison module (Module 10)
and the evaluation framework need. Free-form prose would not be comparable.

The LLM call goes through the fallback chain (Gemini -> Gemma) and returns
validated JSON, so a malformed model response can never corrupt the store.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from ..llm import LLMProvider, get_llm
from ..models import Paper, PaperSummary

logger = logging.getLogger("aria.intel.summarise")

_CLIENT_CONTEXT = (
    "The reader is a quantitative researcher at G-Research (a London quantitative "
    "finance firm). When relevant, note whether the techniques could apply to time "
    "series forecasting, ensemble methods, or financial modelling."
)


class Summariser:
    def __init__(self, llm: Optional[LLMProvider] = None, client_context: str = _CLIENT_CONTEXT):
        self.llm = llm or get_llm()
        self.client_context = client_context

    # ------------------------------------------------------------------ #
    def summarise(self, paper: Paper) -> PaperSummary:
        prompt = self._build_prompt(paper)
        summary = self.llm.generate_structured(prompt, PaperSummary)
        logger.info("summarised: %s", paper.title[:70])
        return summary

    def summarise_many(self, papers: List[Paper]) -> List[PaperSummary]:
        """Summarise a batch. One failure does not sink the rest."""
        out: List[PaperSummary] = []
        for p in papers:
            try:
                out.append(self.summarise(p))
            except Exception as e:  # noqa: BLE001
                logger.warning("Could not summarise %r: %s", p.title[:60], e)
        return out

    # ------------------------------------------------------------------ #
    def _build_prompt(self, paper: Paper) -> str:
        authors = ", ".join(paper.authors[:6]) or "Unknown"
        return (
            "You are a critical research assistant. Read the paper metadata below and "
            "produce a structured critical summary.\n\n"
            f"{self.client_context}\n\n"
            f"Title: {paper.title}\n"
            f"Authors: {authors}\n"
            f"Year: {paper.year or 'unknown'}\n"
            f"Abstract: {paper.abstract or '(no abstract available)'}\n\n"
            "Fill every field concisely and specifically (1-3 sentences each):\n"
            "- problem: the gap or question the paper addresses\n"
            "- method: the core approach/technique\n"
            "- dataset: the data/benchmarks it uses or evaluates on (name them; say "
            "'not specified' if the abstract does not say)\n"
            "- results: the main findings or claimed improvement\n"
            "- limitations: weaknesses, threats to validity, or unaddressed cases\n"
            "- future_directions: what the authors or you suggest next\n"
            "- key_contribution: the single most important novel contribution\n"
            "- relevance_to_client: how/whether this matters for the reader's domain\n"
            "Be critical, not promotional. If the abstract is thin, say what cannot be "
            "assessed rather than inventing detail."
        )
