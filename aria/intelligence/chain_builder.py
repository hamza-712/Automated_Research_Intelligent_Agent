"""Module 9 — Research-chain builder.

Reconstructs how a line of work *evolved*: given a set of papers, it links each one
to the earlier paper it most plausibly descends from, producing an evolutionary
chain (e.g. AdaBoost -> Gradient Boosting -> XGBoost -> LightGBM). This is one of
ARIA's core contributions — turning a flat list of search hits into a structure a
researcher can actually read.

Algorithm (deliberately deterministic, so it is offline-testable and spends no LLM
quota):
  1. Embed every paper (title + abstract) with the local model.
  2. Impose an evolutionary *direction*: research flows forward in time, so an edge
     points from an earlier / more-foundational paper to a later one. Ordering key
     is (year, then citation_count as a tie-break) — undated papers are treated as
     recent leaves so they never wrongly parent a dated classic.
  3. For each paper, pick its single best *ancestor*: the most embedding-similar
     paper that comes before it and clears a similarity threshold. One parent per
     node yields a forest — the natural shape of an evolution chain — and, because
     edges only ever go from earlier to later, the graph is guaranteed acyclic.

Relation labels (`extends` / `builds on` / `related`) are a cheap similarity-based
heuristic by default. `label_relations()` can refine them with the LLM, but the
orchestrator calls that sparingly to respect the Gemini free tier.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

from ..embeddings import Embedder, cosine_similarity
from ..llm import LLMProvider
from ..models import ChainNode, Paper

logger = logging.getLogger("aria.intel.chain")


def _import_networkx():
    try:
        import networkx as nx  # type: ignore
        return nx
    except ImportError as e:  # pragma: no cover - exercised only without the dep
        raise RuntimeError("networkx is not installed (`pip install networkx`).") from e


class ChainBuilder:
    def __init__(self, embedder: Optional[Embedder] = None, min_similarity: float = 0.35):
        self.embedder = embedder or Embedder()
        self.min_similarity = min_similarity

    # ------------------------------------------------------------------ #
    def build(self, papers: Sequence[Paper], min_similarity: Optional[float] = None):
        """Build an evolutionary DAG (networkx.DiGraph) over `papers`."""
        nx = _import_networkx()
        threshold = self.min_similarity if min_similarity is None else min_similarity

        graph = nx.DiGraph()
        papers = [p for p in papers if p.title]
        for p in papers:
            graph.add_node(p.uid, title=p.title, year=p.year,
                           citation_count=p.citation_count or 0, url=p.url, source=p.source)
        if len(papers) < 2:
            return graph

        # Earliest / most-foundational first. Undated papers sort last (leaves).
        order = sorted(papers, key=self._order_key)
        vecs = self.embedder.encode([p.embedding_text() for p in order])

        for i, child in enumerate(order):
            best_parent: Optional[int] = None
            best_sim = threshold
            for j in range(i):  # only earlier papers may be ancestors -> acyclic
                sim = cosine_similarity(vecs[i], vecs[j])
                if sim >= best_sim:
                    best_sim, best_parent = sim, j
            if best_parent is not None:
                parent = order[best_parent]
                graph.add_edge(parent.uid, child.uid,
                               similarity=round(best_sim, 4),
                               relation=_heuristic_relation(best_sim))

        logger.info("chain: %d papers -> %d edges", len(papers), graph.number_of_edges())
        return graph

    @staticmethod
    def _order_key(p: Paper):
        # Earlier year first; within a year the more-cited paper is more foundational.
        # Undated papers get a far-future year so they become leaves, not roots.
        return (p.year if p.year is not None else 9999, -(p.citation_count or 0), p.uid)

    # ------------------------------------------------------------------ #
    def to_chain_nodes(self, graph) -> List[ChainNode]:
        """Flatten the graph into ChainNode records (one per paper)."""
        parent_of = {child: parent for parent, child in graph.edges()}
        nodes: List[ChainNode] = []
        for uid, data in graph.nodes(data=True):
            parent = parent_of.get(uid)
            edge = graph.get_edge_data(parent, uid) if parent else None
            nodes.append(ChainNode(
                paper_uid=uid,
                title=data.get("title", ""),
                parent_uid=parent,
                relation_to_parent=edge.get("relation") if edge else None,
                similarity=edge.get("similarity") if edge else None,
                year=data.get("year"),
            ))
        return nodes

    def roots(self, graph) -> List[str]:
        """Papers with no ancestor — the seeds of each evolutionary line."""
        return [n for n in graph.nodes() if graph.in_degree(n) == 0]

    def main_path(self, graph) -> List[str]:
        """The longest evolutionary line (most hops) through the DAG."""
        nx = _import_networkx()
        if graph.number_of_nodes() == 0:
            return []
        if graph.number_of_edges() == 0:
            return [next(iter(graph.nodes()))]
        return nx.dag_longest_path(graph)

    def render_text(self, graph) -> str:
        """Indented, human-readable view of every chain (one tree per root)."""
        lines: List[str] = []

        def walk(uid: str, depth: int, via: Optional[dict]) -> None:
            data = graph.nodes[uid]
            year = data.get("year") or "?"
            tag = ""
            if via:
                tag = f"  [{via.get('relation')}, sim={via.get('similarity')}]"
            lines.append(f"{'    ' * depth}- {data.get('title', uid)} ({year}){tag}")
            for _, child in graph.out_edges(uid):
                walk(child, depth + 1, graph.get_edge_data(uid, child))

        for root in self.roots(graph):
            walk(root, 0, None)
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    def label_relations(self, graph, papers: Sequence[Paper], llm: LLMProvider) -> None:
        """Optionally refine edge relation labels with the LLM (one call per edge).

        Off by default — the orchestrator calls this only when the daily Gemini
        budget allows, since each edge costs one structured call.
        """
        by_uid: Dict[str, Paper] = {p.uid: p for p in papers}
        for parent_uid, child_uid in list(graph.edges()):
            parent, child = by_uid.get(parent_uid), by_uid.get(child_uid)
            if not parent or not child:
                continue
            try:
                rel = self._llm_relation(parent, child, llm)
                if rel:
                    graph[parent_uid][child_uid]["relation"] = rel
            except Exception as e:  # noqa: BLE001 - labels are best-effort
                logger.warning("relation labelling failed for %s->%s: %s",
                               parent_uid, child_uid, e)

    @staticmethod
    def _llm_relation(parent: Paper, child: Paper, llm: LLMProvider) -> Optional[str]:
        prompt = (
            "Two research papers are linked in an evolution chain. In ONE word, how "
            "does the later paper relate to the earlier one? Choose from: extends, "
            "improves, applies, generalises, contrasts.\n\n"
            f"Earlier ({parent.year}): {parent.title}\n"
            f"Later ({child.year}): {child.title}\n"
            "Answer with the single word only."
        )
        word = llm.generate(prompt).strip().lower().split()
        allowed = {"extends", "improves", "applies", "generalises", "contrasts"}
        return next((w for w in word if w in allowed), None)


def _heuristic_relation(similarity: float) -> str:
    if similarity >= 0.80:
        return "extends"
    if similarity >= 0.55:
        return "builds on"
    return "related"
