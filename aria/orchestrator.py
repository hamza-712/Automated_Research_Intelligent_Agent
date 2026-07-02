"""Module 11 — Orchestrator (the agent loop).

This is the agent: it runs the whole daily pipeline end to end and decides, at each
step, what to do with what it got. One public call — `run_daily(seed)` — chains:

    expand seed -> fetch (all sources, all queries) -> dedupe -> archive -> embed
                -> find what's new -> summarise the new -> build the evolution chain
                -> compare the most relevant -> emit a DailyDigest

Two principles drive the design:
  * Resilience. Every stage is wrapped; a failure is recorded in `digest.notes` and
    the run continues with whatever it has. A daily job must never crash on one bad
    API response — a partial digest still has value.
  * Frugality. The Gemini free tier is tiny (~12/day), so the agent spends calls
    deliberately: summaries are capped and reused from the archive when already
    computed, the chain is built with local embeddings (no LLM), and the comparison
    costs exactly one synthesis call. The Gemini->Gemma fallback handles the rest.

Everything is injectable, so the whole loop runs offline in tests with fakes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import settings
from .embeddings import Embedder, cosine_similarity
from .fetchers import ArxivFetcher, Fetcher, SemanticScholarFetcher, merge_dedupe
from .intelligence import ChainBuilder, Comparator, QueryExpander, Summariser
from .intelligence.chain_builder import build_citation_index, build_coupling_index
from .llm import LLMProvider, get_llm
from .models import DailyDigest, Paper, PaperSummary
from .storage import Database, SeenMemory

logger = logging.getLogger("aria.orchestrator")


class Orchestrator:
    def __init__(
        self,
        *,
        llm: Optional[LLMProvider] = None,
        embedder: Optional[Embedder] = None,
        db: Optional[Database] = None,
        memory: Optional[SeenMemory] = None,
        vector_store=None,
        fetchers: Optional[Sequence[Fetcher]] = None,
        expander: Optional[QueryExpander] = None,
        summariser: Optional[Summariser] = None,
        chain_builder: Optional[ChainBuilder] = None,
        comparator: Optional[Comparator] = None,
        max_queries: int = 4,
        max_per_query: int = 5,
        max_summaries: int = 5,
        max_chain: int = 25,
        max_compare: int = 4,
        verify_chain: bool = True,
        max_verify_edges: int = 15,
        ground_citations: bool = True,
        max_reference_fetches: int = 25,
        use_vector_store: bool = True,
        digest_dir: Optional[Path] = None,
    ):
        # NB: use explicit `is None` checks, never `x or default()`. Several of these
        # objects (e.g. SeenMemory via __len__) are *falsy* when empty, so an `or`
        # would silently discard a perfectly good injected dependency.
        self.embedder = embedder if embedder is not None else Embedder()
        self.llm = llm  # may be None; resolved lazily where needed
        self.db = db if db is not None else Database()
        self.memory = memory if memory is not None else SeenMemory()
        self.fetchers = list(fetchers) if fetchers is not None else [
            ArxivFetcher(), SemanticScholarFetcher()
        ]
        self.expander = expander if expander is not None else \
            QueryExpander(llm=llm, embedder=self.embedder)
        self.summariser = summariser if summariser is not None else Summariser(llm=llm)
        self.chain_builder = chain_builder if chain_builder is not None else \
            ChainBuilder(embedder=self.embedder)
        self.comparator = comparator if comparator is not None else Comparator(llm=llm)
        self.max_queries = max_queries
        self.max_per_query = max_per_query
        self.max_summaries = max_summaries
        self.max_chain = max_chain
        self.max_compare = max_compare
        self.verify_chain = verify_chain
        self.max_verify_edges = max_verify_edges
        self.ground_citations = ground_citations
        self.max_reference_fetches = max_reference_fetches
        self.digest_dir = digest_dir or (settings.data_dir / "digests")
        self.vector_store = vector_store
        if use_vector_store and vector_store is None:
            self.vector_store = self._try_vector_store()

    def _try_vector_store(self):
        """Build a ChromaDB store if possible; the pipeline works fine without one."""
        try:
            from .vector_store import VectorStore
            return VectorStore(embedder=self.embedder)
        except Exception as e:  # noqa: BLE001 - vector store is an optional substrate
            logger.info("Vector store unavailable (%s); continuing without it.", e)
            return None

    # ------------------------------------------------------------------ #
    def run_daily(self, seed: str) -> DailyDigest:
        digest = DailyDigest(seed=seed)
        logger.info("=== ARIA daily run for %r ===", seed)

        queries = self._expand(seed, digest)
        papers = self._fetch(queries, digest)
        self._archive(papers, digest)
        new = self._find_new(papers, digest)
        new = self._rank_by_relevance(seed, new, digest)
        summaries = self._summarise(new, digest)
        self._build_chain(papers, new, digest)
        self._compare(new, summaries, digest)

        self._persist(digest)
        logger.info("=== done: %d new, %d summarised, %d chain edges ===",
                    digest.new_count, len(digest.summaries), len(digest.chain))
        return digest

    # ---- stages -------------------------------------------------------- #
    def _expand(self, seed: str, digest: DailyDigest) -> List[str]:
        try:
            queries = self.expander.expand(
                seed, n=self.max_queries, semantic_filter=self.embedder is not None
            )
        except Exception as e:  # noqa: BLE001
            digest.notes.append(f"expansion failed: {e}")
            queries = [seed]
        digest.expanded_queries = queries
        logger.info("expanded -> %s", queries)
        return queries

    def _fetch(self, queries: Sequence[str], digest: DailyDigest) -> List[Paper]:
        batches: List[List[Paper]] = []
        for q in queries:
            for fetcher in self.fetchers:
                try:
                    batches.append(fetcher.fetch(q, max_results=self.max_per_query))
                except Exception as e:  # noqa: BLE001 - one source failing isn't fatal
                    digest.notes.append(f"{fetcher.name} failed for {q!r}: {e}")
        papers = merge_dedupe(*batches) if batches else []
        digest.fetched_count = len(papers)
        logger.info("fetched %d unique papers", len(papers))
        return papers

    def _archive(self, papers: Sequence[Paper], digest: DailyDigest) -> None:
        try:
            self.db.save_papers(papers)
        except Exception as e:  # noqa: BLE001
            digest.notes.append(f"archive failed: {e}")
        if self.vector_store is not None and papers:
            try:
                self.vector_store.add_papers(papers)
            except Exception as e:  # noqa: BLE001
                digest.notes.append(f"vector store failed: {e}")

    def _find_new(self, papers: Sequence[Paper], digest: DailyDigest) -> List[Paper]:
        new = self.memory.filter_new(papers)
        digest.new_count = len(new)
        digest.new_papers = new
        return new

    def _rank_by_relevance(self, seed: str, new: Sequence[Paper],
                           digest: DailyDigest) -> List[Paper]:
        """Order new papers by embedding similarity to the seed.

        arXiv's newest-first sort returns recent papers that only loosely match a
        broad query, so without this the agent could spend its few summary calls on
        off-topic work. Ranking locally (no LLM cost) means the capped summaries and
        the comparison focus on what's actually most relevant.
        """
        new = list(new)
        if len(new) < 2 or self.embedder is None:
            return new
        try:
            seed_vec = self.embedder.encode_one(seed)
            vecs = self.embedder.encode([p.embedding_text() for p in new])
            ranked = [p for p, _ in sorted(
                zip(new, vecs),
                key=lambda pv: cosine_similarity(seed_vec, pv[1]),
                reverse=True,
            )]
            digest.new_papers = ranked   # reflect the relevance order in the digest
            return ranked
        except Exception as e:  # noqa: BLE001 - ranking is a refinement, not critical
            digest.notes.append(f"relevance ranking failed: {e}")
            return new

    def _summarise(self, new: Sequence[Paper], digest: DailyDigest) -> Dict[str, PaperSummary]:
        summaries: Dict[str, PaperSummary] = {}
        for p in list(new)[: self.max_summaries]:
            cached = self._cached_summary(p.uid)
            if cached is not None:
                summaries[p.uid] = cached
                continue
            try:
                s = self.summariser.summarise(p)
                summaries[p.uid] = s
                try:
                    self.db.save_summary(p.uid, s)
                except Exception as e:  # noqa: BLE001
                    digest.notes.append(f"could not store summary for {p.uid}: {e}")
            except Exception as e:  # noqa: BLE001
                digest.notes.append(f"summary failed for {p.title[:50]!r}: {e}")
        digest.summaries = summaries
        return summaries

    def _cached_summary(self, uid: str) -> Optional[PaperSummary]:
        try:
            return self.db.get_summary(uid)
        except Exception:  # noqa: BLE001
            return None

    def _build_chain(self, papers: Sequence[Paper], new: Sequence[Paper],
                     digest: DailyDigest) -> None:
        # Chain the (bounded) fetched set so new papers are placed in their lineage.
        material = self._chain_material(papers, new)
        if len(material) < 2:
            return
        try:
            # Sprint 6: ground the chain in real citations where S2 has them. Edges then
            # follow citation arrows (not just similarity + time); falls back to
            # similarity per-paper wherever references are missing.
            references = self._fetch_references(material, digest)
            citations = build_citation_index(material, references) if references else None
            coupling = build_coupling_index(references) if references else None
            graph = self.chain_builder.build(material, citations=citations, coupling=coupling)
            # Verify edges (relation type + explanation + confidence). Best-effort and
            # capped; skipped when no LLM is configured so chains still build offline.
            if self.verify_chain and self.llm is not None:
                try:
                    self.chain_builder.verify_edges(
                        graph, material, self.llm, max_edges=self.max_verify_edges)
                except Exception as e:  # noqa: BLE001
                    digest.notes.append(f"chain verification skipped: {e}")
            digest.chain = self.chain_builder.to_chain_nodes(graph)
            digest.main_path = self.chain_builder.main_path(graph)
        except Exception as e:  # noqa: BLE001
            digest.notes.append(f"chain build failed: {e}")

    def _fetch_references(self, material: Sequence[Paper], digest: DailyDigest) -> Dict[str, list]:
        """Fetch S2 references for the chain material (best-effort, rate-limited, capped).

        Only runs when a Semantic Scholar fetcher is already configured — so offline runs
        with injected fakes make no network calls. Each paper costs one S2 request, so the
        cap keeps a daily run bounded.
        """
        if not self.ground_citations:
            return {}
        s2 = next((f for f in self.fetchers if isinstance(f, SemanticScholarFetcher)), None)
        if s2 is None:
            return {}
        refs_by_uid: Dict[str, list] = {}
        for p in list(material)[: self.max_reference_fetches]:
            request_id = (p.paper_id or (f"ARXIV:{p.arxiv_id}" if p.arxiv_id else None)
                          or (f"DOI:{p.doi}" if p.doi else None))
            if not request_id:
                continue
            try:
                refs = s2.fetch_references(request_id)
            except Exception as e:  # noqa: BLE001 - grounding is an enrichment, never fatal
                digest.notes.append(f"reference fetch failed for {p.uid}: {e}")
                continue
            if refs:
                refs_by_uid[p.uid] = refs
        if refs_by_uid:
            logger.info("citation grounding: references for %d/%d chained papers",
                        len(refs_by_uid), min(len(material), self.max_reference_fetches))
        return refs_by_uid

    def _chain_material(self, papers: Sequence[Paper], new: Sequence[Paper]) -> List[Paper]:
        """New papers plus the most-cited context, capped for a readable chain."""
        new_uids = {p.uid for p in new}
        context = sorted((p for p in papers if p.uid not in new_uids),
                         key=lambda p: p.citation_count or 0, reverse=True)
        material = list(new) + context
        return material[: self.max_chain]

    def _compare(self, new: Sequence[Paper], summaries: Dict[str, PaperSummary],
                 digest: DailyDigest) -> None:
        to_compare = [p for p in new if p.uid in summaries][: self.max_compare]
        if len(to_compare) < 2:
            return
        try:
            digest.comparison = self.comparator.compare(to_compare, summaries)
        except Exception as e:  # noqa: BLE001
            digest.notes.append(f"comparison failed: {e}")

    # ---- persistence --------------------------------------------------- #
    def _persist(self, digest: DailyDigest) -> None:
        try:
            out_dir = self.digest_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = digest.generated_at.strftime("%Y%m%d-%H%M%S")
            safe_seed = "".join(c if c.isalnum() else "-" for c in digest.seed)[:40]
            path = out_dir / f"{safe_seed}-{stamp}.json"
            path.write_text(digest.model_dump_json(indent=2), encoding="utf-8")
            logger.info("digest written to %s", path)
        except Exception as e:  # noqa: BLE001 - persistence is best-effort
            digest.notes.append(f"digest persist failed: {e}")

    def close(self) -> None:
        try:
            self.db.close()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------- #
def render_digest_markdown(digest: DailyDigest) -> str:
    """Human-readable digest for the terminal, the dashboard, or the report."""
    lines = [
        f"# ARIA daily digest — {digest.seed}",
        f"_generated {digest.generated_at:%Y-%m-%d %H:%M}_",
        "",
        f"- Expanded queries: {', '.join(digest.expanded_queries) or '—'}",
        f"- Fetched: {digest.fetched_count} unique papers; **{digest.new_count} new**",
        f"- Summarised: {len(digest.summaries)}",
        "",
    ]

    if digest.summaries:
        lines.append("## New papers (critical summaries)")
        for p in digest.new_papers:
            s = digest.summaries.get(p.uid)
            if not s:
                continue
            lines += [
                f"### {p.title} ({p.year or '?'})",
                f"- **Problem:** {s.problem}",
                f"- **Method:** {s.method}",
                f"- **Results:** {s.results}",
                f"- **Limitations:** {s.limitations}",
                f"- **Relevance:** {s.relevance_to_client or '—'}",
                "",
            ]

    if digest.chain:
        lines += ["## Research evolution chain", "", _render_chain(digest), ""]

    if digest.comparison and digest.comparison.key_differences:
        lines += ["## Key differences across the new work"]
        lines += [f"- {d}" for d in digest.comparison.key_differences]
        lines.append("")

    if digest.notes:
        lines += ["## Notes", *[f"- {n}" for n in digest.notes]]

    return "\n".join(lines)


def _render_chain(digest: DailyDigest) -> str:
    """Indented tree from the digest's ChainNode list."""
    children: Dict[Optional[str], List] = {}
    title = {}
    for node in digest.chain:
        children.setdefault(node.parent_uid, []).append(node)
        title[node.paper_uid] = node.title
    roots = children.get(None, [])

    out: List[str] = []

    def walk(node, depth: int) -> None:
        rel = f"  [{node.relation_to_parent}, sim={node.similarity}]" if node.parent_uid else ""
        out.append(f"{'    ' * depth}- {node.title} ({node.year or '?'}){rel}")
        for child in children.get(node.paper_uid, []):
            walk(child, depth + 1)

    for root in roots:
        walk(root, 0)
    return "\n".join(out)
