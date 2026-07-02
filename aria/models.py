"""Module 2 — Data models.

Pydantic schemas shared across ARIA. Keeping every record typed means:
  * fetchers from different sources produce one consistent `Paper` shape, and
  * anything the LLM returns is validated before downstream code touches it.

Design choice: a single canonical `Paper` model with a stable `uid` is the spine
of the whole system. Dedupe, storage keys, vector-store ids and graph nodes all
key off `uid`, so getting it right here keeps every later module simple.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class Paper(BaseModel):
    """A normalised academic paper from any source (arXiv, Semantic Scholar, ...)."""

    title: str
    authors: List[str] = Field(default_factory=list)
    abstract: str = ""
    url: str
    source: str = "unknown"          # "arxiv" | "semantic_scholar" | ...
    published: Optional[date] = None
    # External identifiers — used for dedupe and citation linking.
    arxiv_id: Optional[str] = None
    doi: Optional[str] = None
    paper_id: Optional[str] = None   # source-native id (e.g. Semantic Scholar paperId)
    citation_count: Optional[int] = None

    @field_validator("title", "abstract", mode="before")
    @classmethod
    def _strip(cls, v: object) -> str:
        return v.strip() if isinstance(v, str) else (v or "")

    @property
    def uid(self) -> str:
        """A stable unique id for dedupe.

        Prefers a real identifier; otherwise hashes the normalised title so the
        same paper from two sources collapses to one entry.
        """
        for candidate in (self.doi, self.arxiv_id, self.paper_id):
            if candidate:
                return str(candidate).lower()
        norm = "".join(self.title.lower().split())
        return "title:" + hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]

    @property
    def year(self) -> Optional[int]:
        return self.published.year if self.published else None

    def short(self) -> str:
        authors = ", ".join(self.authors[:3]) + (" et al." if len(self.authors) > 3 else "")
        when = f" ({self.published})" if self.published else ""
        return f"{self.title}{when} — {authors} [{self.source}]"

    def embedding_text(self) -> str:
        """Text used to embed this paper (title carries most signal, abstract adds context)."""
        return f"{self.title}\n\n{self.abstract}".strip()


class PaperSummary(BaseModel):
    """Structured critical summary produced by the summariser (Module 8)."""

    problem: str
    method: str
    results: str
    limitations: str
    future_directions: str
    # Optional convenience fields the LLM can fill.
    key_contribution: Optional[str] = None
    relevance_to_client: Optional[str] = None  # framed for G-Research's domain


class ChainNode(BaseModel):
    """One node in a research-evolution chain (Module 9)."""

    paper_uid: str
    title: str
    relation_to_parent: Optional[str] = None   # "improves" | "extends" | "applies" | ...
    parent_uid: Optional[str] = None
    similarity: Optional[float] = None          # 0..1 embedding similarity to parent
    year: Optional[int] = None


class ComparisonResult(BaseModel):
    """Output of the comparative-analysis framework (Module 10).

    `rows` maps each comparison dimension to a per-paper value, keyed by paper uid.
    """

    paper_uids: List[str]
    dimensions: List[str] = Field(
        default_factory=lambda: [
            "problem",
            "method",
            "dataset",
            "results",
            "limitations",
            "future_directions",
        ]
    )
    rows: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    key_differences: List[str] = Field(default_factory=list)


class DailyDigest(BaseModel):
    """The output of one autonomous daily run (Module 11, the orchestrator).

    A single serialisable record of everything the agent did that day: which queries
    it expanded the seed into, what it fetched, what was genuinely new, the critical
    summaries, the reconstructed evolution chain, and the comparative analysis. This
    is what the Sprint 4 dashboard renders and what the evaluation reads.
    """

    seed: str
    generated_at: datetime = Field(default_factory=datetime.now)
    expanded_queries: List[str] = Field(default_factory=list)
    fetched_count: int = 0
    new_count: int = 0
    new_papers: List[Paper] = Field(default_factory=list)
    summaries: Dict[str, PaperSummary] = Field(default_factory=dict)
    chain: List[ChainNode] = Field(default_factory=list)
    main_path: List[str] = Field(default_factory=list)
    comparison: Optional[ComparisonResult] = None
    # Non-fatal issues recorded for transparency (a failed stage never sinks the run).
    notes: List[str] = Field(default_factory=list)
