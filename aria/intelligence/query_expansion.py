"""Module 7 — Query / keyword expansion.

Takes a scholar's seed topic (e.g. "XGBoost") and produces a small set of focused
search queries that broaden coverage without drifting off-topic. This is one of
ARIA's genuine contributions — not "ask the LLM for synonyms", but a controlled
expansion that the rest of the pipeline can trust.

Algorithm (two stages):
  1. LLM expansion — ask the model for candidate sub-topics / related techniques /
     successor methods, returned as structured JSON (validated).
  2. Optional semantic filtering — if an Embedder is supplied, drop candidates whose
     embedding is too far from the seed (off-topic) or too close to each other
     (near-duplicates). This keeps the query set diverse but relevant.

The LLM call goes through the fallback chain, so it works on Gemini and, once the
quota is gone, on local Gemma — no code change needed.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from pydantic import BaseModel, Field

from ..embeddings import Embedder, cosine_similarity
from ..llm import LLMProvider, get_llm

logger = logging.getLogger("aria.intel.expand")


class _Expansion(BaseModel):
    """Schema the LLM must fill."""
    keywords: List[str] = Field(default_factory=list)


class QueryExpander:
    def __init__(self, llm: Optional[LLMProvider] = None, embedder: Optional[Embedder] = None):
        self.llm = llm or get_llm()
        self.embedder = embedder  # optional; only needed for semantic filtering

    # ------------------------------------------------------------------ #
    def expand(self, topic: str, n: int = 5, semantic_filter: bool = False,
               min_relevance: float = 0.30, max_redundancy: float = 0.92) -> List[str]:
        """Return up to `n` expanded queries for `topic` (seed always included first)."""
        prompt = (
            "You are a research librarian helping monitor academic literature for a "
            "quantitative research firm. Expand the seed topic into specific, search-ready "
            f"queries suitable for arXiv and Semantic Scholar.\n\n"
            f"Seed topic: {topic!r}\n"
            f"Return {n} concise queries covering: closely related techniques, known "
            "successor/improved methods, and key application areas. Avoid vague or "
            "single-word terms."
        )

        try:
            result = self.llm.generate_structured(prompt, _Expansion)
            candidates = [k.strip() for k in result.keywords if k.strip()]
        except Exception as e:  # noqa: BLE001 - never let expansion crash the pipeline
            logger.warning("Query expansion failed (%s); falling back to seed only.", e)
            candidates = []

        # Always keep the original seed, de-duplicate case-insensitively, seed first.
        queries = _dedupe_keep_order([topic, *candidates])

        if semantic_filter and self.embedder is not None and len(queries) > 1:
            queries = self._semantic_filter(topic, queries, min_relevance, max_redundancy)

        return queries[: n + 1]  # seed + up to n

    # ------------------------------------------------------------------ #
    def _semantic_filter(self, seed: str, queries: List[str],
                         min_relevance: float, max_redundancy: float) -> List[str]:
        """Drop off-topic candidates and near-duplicates using embeddings."""
        vecs = self.embedder.encode(queries)
        seed_vec = vecs[0]

        kept: List[str] = [queries[0]]            # always keep seed
        kept_vecs: List[List[float]] = [seed_vec]

        for q, v in zip(queries[1:], vecs[1:]):
            if cosine_similarity(seed_vec, v) < min_relevance:
                logger.debug("drop off-topic candidate: %r", q)
                continue
            if any(cosine_similarity(v, kv) > max_redundancy for kv in kept_vecs):
                logger.debug("drop near-duplicate candidate: %r", q)
                continue
            kept.append(q)
            kept_vecs.append(v)
        return kept


def _dedupe_keep_order(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for it in items:
        key = it.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(it.strip())
    return out
