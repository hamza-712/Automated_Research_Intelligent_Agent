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

Honesty (Sprint 5): the structural step above establishes *relatedness* and an
*inferred* (temporal) direction — it does NOT prove that the later paper built on the
earlier one (they could be independent work on the same topic). So an unverified edge is
only ever labelled `related`, with `provenance=["similarity"]` and
`direction_basis="temporal"`. A lineage *type* (`extends`, `improves`, `parallel`, …), a
one-line *explanation*, and a higher *confidence tier* are assigned only by
`verify_edges()`, which reads both abstracts with the LLM. Confidence is capped at
`Candidate` while the only evidence is similarity; citation grounding (Sprint 6) is what
lifts an edge to `Medium`/`High`.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

from ..embeddings import Embedder, cosine_similarity
from ..llm import LLMProvider
from ..models import ChainNode, Paper, RelationVerdict

logger = logging.getLogger("aria.intel.chain")

# Relation vocabulary. `parallel` = related but independent; `related` = unverified
# relatedness (the honest default before any LLM/citation evidence).
RELATION_TYPES = frozenset({
    "extends", "improves", "applies", "compares", "contradicts",
    "parallel", "unrelated", "related",
})

# Map common near-synonyms a model may return onto the canonical vocabulary, so an
# informative verdict isn't lost to the "related" fallback on an exact-match miss.
_RELATION_SYNONYMS = {
    "builds on": "extends", "builds-on": "extends", "builds": "extends",
    "extend": "extends", "generalises": "extends", "generalizes": "extends",
    "generalisation": "extends", "generalization": "extends",
    "improve": "improves", "improving": "improves", "enhances": "improves",
    "apply": "applies", "application": "applies", "uses": "applies",
    "compare": "compares", "comparison": "compares", "competes": "compares",
    "contrast": "contradicts", "contrasts": "contradicts", "contradict": "contradicts",
    "independent": "parallel", "concurrent": "parallel", "unrelated to": "unrelated",
}


def _canonical_relation(raw: str) -> str:
    rel = raw.strip().lower()
    rel = _RELATION_SYNONYMS.get(rel, rel)
    return rel if rel in RELATION_TYPES else "related"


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
                sim = round(best_sim, 4)
                # Honest default: relatedness only, direction inferred from time.
                graph.add_edge(parent.uid, child.uid,
                               similarity=sim,
                               relation="related",
                               explanation=None,
                               confidence=_edge_confidence(sim, None),
                               provenance=["similarity"],
                               direction_basis="temporal")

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
            confidence = edge.get("confidence") if edge else None
            provenance = list(edge.get("provenance", [])) if edge else []
            tier = _tier(confidence, provenance) if (edge and confidence is not None) else None
            nodes.append(ChainNode(
                paper_uid=uid,
                title=data.get("title", ""),
                parent_uid=parent,
                relation_to_parent=edge.get("relation") if edge else None,
                similarity=edge.get("similarity") if edge else None,
                year=data.get("year"),
                explanation=edge.get("explanation") if edge else None,
                confidence=confidence,
                confidence_tier=tier,
                provenance=provenance,
                direction_basis=edge.get("direction_basis", "temporal") if edge else "temporal",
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
                conf = via.get("confidence")
                tier = _tier(conf, via.get("provenance", [])) if conf is not None else "?"
                tag = f"  [{via.get('relation')}, {tier}, sim={via.get('similarity')}]"
            lines.append(f"{'    ' * depth}- {data.get('title', uid)} ({year}){tag}")
            for _, child in graph.out_edges(uid):
                walk(child, depth + 1, graph.get_edge_data(uid, child))

        for root in self.roots(graph):
            walk(root, 0, None)
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    def verify_edges(self, graph, papers: Sequence[Paper], llm: LLMProvider,
                     max_edges: Optional[int] = None) -> int:
        """Verify each edge with the LLM: assign a relation *type*, an *explanation*,
        and an updated *confidence* by reading both abstracts.

        Turns an unverified `related` similarity link into an evidenced verdict (or a
        `parallel`/`unrelated` decline). Best-effort and budget-aware: strongest edges
        are verified first, one structured call each, and any failure leaves that edge
        as-is. Returns the number of edges verified. Prefer routing this through local
        Gemma (via the fallback chain) so it does not exhaust the Gemini day.
        """
        by_uid: Dict[str, Paper] = {p.uid: p for p in papers}
        edges = sorted(graph.edges(),
                       key=lambda e: graph.get_edge_data(*e).get("similarity", 0.0),
                       reverse=True)
        if max_edges is not None:
            edges = edges[:max_edges]

        verified = 0
        for parent_uid, child_uid in edges:
            parent, child = by_uid.get(parent_uid), by_uid.get(child_uid)
            if not parent or not child:
                continue
            try:
                verdict = self._verify_pair(parent, child, llm)
            except Exception as e:  # noqa: BLE001 - verification is best-effort
                logger.warning("edge verification failed for %s->%s: %s",
                               parent_uid, child_uid, e)
                continue
            data = graph[parent_uid][child_uid]
            data["relation"] = _canonical_relation(verdict.relation_type)
            data["explanation"] = (verdict.explanation or "").strip() or None
            data["confidence"] = _edge_confidence(data.get("similarity", 0.0), verdict)
            data["provenance"] = list(dict.fromkeys(data.get("provenance", []) + ["llm"]))
            verified += 1

        logger.info("verified %d/%d chain edges via LLM", verified, len(edges))
        return verified

    @staticmethod
    def _verify_pair(parent: Paper, child: Paper, llm: LLMProvider) -> RelationVerdict:
        prompt = (
            "You are mapping how research evolves. Two papers are shown, EARLIER and "
            "LATER. The later paper may build on the earlier one, or they may be "
            "independent work on the same topic — do not assume a link exists.\n\n"
            f"EARLIER ({parent.year}): {parent.title}\n{parent.abstract or '(no abstract)'}\n\n"
            f"LATER ({child.year}): {child.title}\n{child.abstract or '(no abstract)'}\n\n"
            "Set relation_type to one of: extends, improves, applies, compares, "
            "contradicts, parallel (related but independent), unrelated. "
            "In 'explanation', state in one sentence what the later paper changes or adds "
            "relative to the earlier (or why they are parallel/unrelated). "
            "Set confidence between 0 and 1 for how sure you are of this relation."
        )
        return llm.generate_structured(prompt, RelationVerdict)


def _edge_confidence(similarity: float, verdict: Optional[RelationVerdict]) -> float:
    """Combine the similarity prior with the LLM verdict into a 0..1 edge confidence.

    Heuristic v1 (documented in EVOLUTION_CHAINS.md): similarity alone is only a
    relatedness prior, so an unverified edge is deliberately modest; an `unrelated`
    verdict collapses it; `parallel`/`compares` are related but not clean lineage.
    """
    base = max(0.0, min(1.0, similarity))
    if verdict is None:
        return round(0.6 * base, 3)
    if verdict.relation_type == "unrelated":
        return round(0.15 * base, 3)
    conf = 0.5 * base + 0.5 * max(0.0, min(1.0, verdict.confidence))
    if verdict.relation_type in ("parallel", "compares"):
        conf *= 0.85
    return round(min(1.0, conf), 3)


def _tier(confidence: Optional[float], provenance: Sequence[str]) -> str:
    """Map (confidence, provenance) to a tier. Similarity-only never exceeds Candidate;
    citation/co-citation evidence (Sprint 6) is what unlocks Medium/High."""
    if confidence is None:
        return "Weak"
    has_citation = "citation" in provenance
    has_coupling = "co-citation" in provenance or "bibliographic-coupling" in provenance
    if has_citation and confidence >= 0.60:
        return "High"
    if (has_citation or has_coupling) and confidence >= 0.45:
        return "Medium"
    if confidence >= 0.40:
        return "Candidate"
    return "Weak"
