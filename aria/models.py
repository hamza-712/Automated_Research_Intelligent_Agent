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
from dataclasses import dataclass, field as dc_field
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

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


@dataclass(frozen=True)
class Reference:
    """One outgoing citation from a paper to a paper it references (Sprint 6).

    `intents` come from Semantic Scholar's citation-intent classifier
    (`background` | `methodology` | `result`); `is_influential` is S2's flag for a
    citation used substantively (not merely listed); `contexts` are the sentence(s)
    around the citation. Together they separate a real methodological debt from a
    perfunctory background mention without spending an LLM call.
    """
    cited_paper_id: Optional[str]
    cited_arxiv: Optional[str]
    cited_doi: Optional[str]
    cited_title: str = ""
    intents: Tuple[str, ...] = dc_field(default_factory=tuple)
    is_influential: bool = False
    contexts: Tuple[str, ...] = dc_field(default_factory=tuple)

    @property
    def is_substantive(self) -> bool:
        """First-pass, LLM-free verdict: a methodology/result intent or an influential
        citation is substantive; a background-only mention is treated as perfunctory."""
        return self.is_influential or bool({"methodology", "result"} & set(self.intents))


class PaperSummary(BaseModel):
    """Structured critical summary produced by the summariser (Module 8).

    Six fixed critical dimensions (problem, method, dataset, results, limitations,
    future_directions) as specified in the proposal — kept in a stable order so
    summaries stay comparable. `dataset` defaults to "" so digests written before it
    was added still load.
    """

    problem: str
    method: str
    dataset: str = ""
    results: str
    limitations: str
    future_directions: str
    # Optional convenience fields the LLM can fill.
    key_contribution: Optional[str] = None
    relevance_to_client: Optional[str] = None  # framed for G-Research's domain


class RelationVerdict(BaseModel):
    """An LLM judgement of how a later paper relates to an earlier one (Sprint 5).

    Produced by reading both abstracts. `relation_type` includes `parallel` (related
    but independent) and `unrelated`, so the model can decline to assert lineage
    instead of being forced to invent one.
    """

    relation_type: str = "related"   # extends|improves|applies|compares|contradicts|parallel|unrelated|related
    explanation: str = ""            # one line: what the later paper changed vs the earlier
    confidence: float = 0.0          # 0..1, the model's own confidence in the relation


class ChainNode(BaseModel):
    """One node in a research-evolution chain (Module 9), plus its edge to its parent.

    Sprint 5 makes the edge *honest*: an unverified link is only ever `related` with
    `provenance=["similarity"]` and `direction_basis="temporal"` (an inferred, not
    evidenced, direction). A lineage type (`extends`, `improves`, …) and an
    `explanation` are set only when an LLM has verified the pair.
    """

    paper_uid: str
    title: str
    relation_to_parent: Optional[str] = None   # relation TYPE: related|extends|parallel|...
    parent_uid: Optional[str] = None
    similarity: Optional[float] = None          # 0..1 embedding similarity to parent
    year: Optional[int] = None
    # Sprint 5 — trustworthy-edge fields:
    explanation: Optional[str] = None           # what changed (only when LLM-verified)
    confidence: Optional[float] = None           # 0..1 combined edge confidence
    confidence_tier: Optional[str] = None        # High | Medium | Candidate | Weak
    provenance: List[str] = Field(default_factory=list)   # e.g. ["similarity","llm"]
    direction_basis: str = "temporal"            # "temporal" (inferred) | "citation"


class SummaryRating(BaseModel):
    """One evaluator's Likert scores (1–5) for a paper's critical summary (Module 19).

    Flat by design so an LLM evaluator can fill it via `generate_structured`."""
    faithfulness: int = 3      # does the summary reflect the paper without hallucinating?
    coverage: int = 3          # are the critical dimensions actually covered?
    usefulness: int = 3        # would this help a researcher triage the paper?
    comment: str = ""


class EdgeRating(BaseModel):
    """One evaluator's Likert scores (1–5) for a single research-chain edge (Module 19)."""
    lineage_plausible: int = 3     # is the claimed parent→child link believable?
    explanation_quality: int = 3   # is the 'what changed' explanation accurate/useful?
    comment: str = ""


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
