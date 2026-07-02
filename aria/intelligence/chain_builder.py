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
from datetime import date
from typing import Dict, List, Optional, Sequence

from ..embeddings import Embedder, cosine_similarity
from ..llm import LLMProvider
from ..models import ChainNode, Paper, Reference, RelationVerdict

# A citation graph over a *specific* paper set: citing_uid -> {cited_uid: Reference}.
# Only intra-set citations are kept (edges to papers we don't have are irrelevant here).
CitationIndex = Dict[str, Dict[str, Reference]]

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


# Similarity floor for drawing an edge, calibrated per embedder on the known-lineage corpus
# (scripts/calibrate.py). MiniLM's cosine similarities are well-separated, so an absolute
# floor works — 0.40 maximised edge-F1 without over-connecting founders. Models whose
# similarity distribution is high and narrow (e.g. SPECTER) are *not* threshold-friendly and
# fall back to the conservative default pending a rank-based linkage rule (future work).
DEFAULT_MIN_SIMILARITY = 0.35
_CALIBRATED_MIN_SIMILARITY = {"all-MiniLM-L6-v2": 0.40}


def _calibrated_threshold(embedder) -> float:
    name = (getattr(embedder, "model_name", "") or "").split("/")[-1]
    return _CALIBRATED_MIN_SIMILARITY.get(name, DEFAULT_MIN_SIMILARITY)


def _import_networkx():
    try:
        import networkx as nx  # type: ignore
        return nx
    except ImportError as e:  # pragma: no cover - exercised only without the dep
        raise RuntimeError("networkx is not installed (`pip install networkx`).") from e


class ChainBuilder:
    def __init__(self, embedder: Optional[Embedder] = None,
                 min_similarity: Optional[float] = None):
        self.embedder = embedder if embedder is not None else Embedder()
        # None -> the per-embedder calibrated floor (0.40 for the default MiniLM).
        self.min_similarity = (_calibrated_threshold(self.embedder)
                               if min_similarity is None else min_similarity)

    # ------------------------------------------------------------------ #
    def build(self, papers: Sequence[Paper], min_similarity: Optional[float] = None,
              citations: Optional[CitationIndex] = None,
              coupling: Optional[Dict[str, Dict[str, int]]] = None,
              coupling_min: int = 3):
        """Build an evolutionary DAG (networkx.DiGraph) over `papers`.

        Without `citations` this is the honest Sprint 5 behaviour: relatedness edges with
        temporal direction. With a `citations` index (Sprint 6), a paper is preferentially
        linked to the earlier paper it *actually cites* — a real methodological arrow — and
        only falls back to similarity when it cites nothing in the set. A cited edge records
        `provenance=[...,"citation"]` and `direction_basis="citation"` (evidenced, not
        inferred), and whether that citation is substantive (vs perfunctory background).

        `coupling` (uid->uid->shared-reference count) corroborates an *uncited* edge: two
        papers sharing >= `coupling_min` references are bibliographically coupled, which
        lifts an otherwise similarity-only edge to Medium.
        """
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
            sims = {j: cosine_similarity(vecs[i], vecs[j]) for j in range(i)}
            parent_idx, ref = self._select_parent(i, child, order, sims, threshold, citations)
            if parent_idx is None:
                continue
            parent = order[parent_idx]
            sim = round(sims[parent_idx], 4)
            cited = ref is not None
            substantive = ref.is_substantive if ref else False
            shared = coupling.get(child.uid, {}).get(parent.uid, 0) if coupling else 0
            coupled = (not cited) and shared >= coupling_min
            provenance = ["similarity"]
            if cited:
                # A substantive citation is lineage evidence ("citation"); a perfunctory
                # background mention is only a weak signal ("citation-weak") and does not,
                # on its own, lift the edge past Candidate.
                provenance.append("citation" if substantive else "citation-weak")
            if coupled:
                provenance.append("bibliographic-coupling")
            graph.add_edge(
                parent.uid, child.uid,
                similarity=sim,
                relation="related",
                explanation=None,
                confidence=_edge_confidence(sim, None, cited=cited,
                                            substantive=substantive, coupled=coupled),
                provenance=provenance,
                direction_basis="citation" if cited else "temporal",
                cited=cited,
                citation_substantive=substantive if cited else None,
                citation_intents=list(ref.intents) if ref else [],
                shared_references=shared,
            )

        logger.info("chain: %d papers -> %d edges (citations=%s)",
                    len(papers), graph.number_of_edges(), citations is not None)
        return graph

    @staticmethod
    def _select_parent(i, child, order, sims, threshold, citations):
        """Pick (parent_index, Reference|None) for `child` (at position i in `order`).

        Design: citations **ground** and **rescue**, they do not **override**.
          1. Pick the most-similar earlier paper above the floor (the structural choice). If
             that paper is also cited by the child, the edge is marked citation-grounded.
          2. Only if *nothing* clears the floor but the child cites an earlier paper do we
             link the most-similar cited predecessor — a rescue of a link similarity missed.

        We deliberately do **not** let a citation move the parent away from the similarity
        choice. An earlier version did (prefer the most-recent / any cited predecessor); on a
        corpus with *branching* lineages that regressed accuracy — a paper cites siblings and
        the shared ancestor alike, so overriding collapses a tree into a chain. Recency suits
        linear lineages, similarity suits branching ones, and no mechanical rule tells them
        apart; that needs claim/intent-level reasoning (Deep Search, future work). See
        DESIGN_LOG Step 18. So here citations add *evidence and confidence*, not a re-ordering
        of the similarity neighbourhood.
        """
        child_cites = citations.get(child.uid, {}) if citations else {}

        best_j: Optional[int] = None
        best_sim = threshold
        for j in range(i):  # only earlier papers may be ancestors -> acyclic
            if sims[j] >= best_sim:
                best_sim, best_j = sims[j], j
        if best_j is not None:
            return best_j, child_cites.get(order[best_j].uid)  # grounded iff that pick is cited

        # Rescue: nothing above the floor, but the child cites an earlier paper -> link the
        # most-similar cited predecessor (recover a link the similarity floor hid).
        cited = [j for j in range(i) if order[j].uid in child_cites]
        if cited:
            j = max(cited, key=lambda k: sims[k])
            return j, child_cites[order[j].uid]
        return None, None

    @staticmethod
    def _order_key(p: Paper):
        # Earliest publication first (full date, not just year, so same-year papers keep
        # their true order). More-cited breaks the rare exact-date tie. Undated papers get
        # a far-future date so they become leaves, not roots.
        return (p.published or date.max, -(p.citation_count or 0), p.uid)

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


def build_citation_index(papers: Sequence[Paper],
                         references_by_uid: Dict[str, Sequence[Reference]]) -> CitationIndex:
    """Reduce raw reference lists to intra-set citation edges: citing_uid -> {cited_uid: Reference}.

    A reference resolves to a paper in our set if any of its identifiers (S2 paperId, arXiv,
    DOI) matches that paper — so a citation is caught regardless of which id our copy is keyed
    on. References to papers outside the set are dropped (not part of this chain).
    """
    id_to_uid: Dict[str, str] = {}
    for p in papers:
        for ident in (p.paper_id, p.arxiv_id, p.doi):
            if ident:
                id_to_uid[str(ident).lower()] = p.uid

    index: CitationIndex = {}
    for citing_uid, refs in references_by_uid.items():
        cited: Dict[str, Reference] = {}
        for ref in refs:
            for ident in (ref.cited_paper_id, ref.cited_arxiv, ref.cited_doi):
                if ident and str(ident).lower() in id_to_uid:
                    cited_uid = id_to_uid[str(ident).lower()]
                    if cited_uid != citing_uid:
                        cited[cited_uid] = ref
                    break
        if cited:
            index[citing_uid] = cited
    return index


def build_coupling_index(references_by_uid: Dict[str, Sequence[Reference]]
                         ) -> Dict[str, Dict[str, int]]:
    """Bibliographic-coupling counts: how many references each pair of papers shares.

    Returns a symmetric uid->uid->count map. Two papers that cite many of the same works
    are addressing the same problem with a shared intellectual base — corroboration for a
    link even when neither cites the other.
    """
    refsets: Dict[str, set] = {}
    for uid, refs in references_by_uid.items():
        ids = set()
        for r in refs:
            key = r.cited_paper_id or r.cited_arxiv or r.cited_doi
            if key:
                ids.add(str(key).lower())
        refsets[uid] = ids

    uids = list(refsets)
    coupling: Dict[str, Dict[str, int]] = {u: {} for u in uids}
    for a in range(len(uids)):
        for b in range(a + 1, len(uids)):
            ua, ub = uids[a], uids[b]
            shared = len(refsets[ua] & refsets[ub])
            if shared:
                coupling[ua][ub] = shared
                coupling[ub][ua] = shared
    return coupling


def _edge_confidence(similarity: float, verdict: Optional[RelationVerdict],
                     cited: bool = False, substantive: bool = False,
                     coupled: bool = False) -> float:
    """Combine the similarity prior, the LLM verdict, and citation grounding into a 0..1
    edge confidence.

    v2 (EVOLUTION_CHAINS.md): similarity alone is only a relatedness prior, so an unverified,
    uncited edge is deliberately modest; an `unrelated` verdict collapses it; `parallel`/
    `compares` are related but not clean lineage. A *substantive* citation is strong direct
    evidence and pulls confidence up; a *perfunctory* (background-only) citation is weak
    corroboration and lifts it only slightly.
    """
    base = max(0.0, min(1.0, similarity))
    if verdict is None:
        conf = 0.6 * base
    elif verdict.relation_type == "unrelated":
        conf = 0.15 * base
    else:
        conf = 0.5 * base + 0.5 * max(0.0, min(1.0, verdict.confidence))
        if verdict.relation_type in ("parallel", "compares"):
            conf *= 0.85

    if cited and substantive:
        conf = 0.6 * conf + 0.4          # a vetted methodological citation is strong
    elif cited:
        conf = 0.8 * conf + 0.12         # perfunctory/background citation: mild lift
    elif coupled:
        conf = 0.85 * conf + 0.10        # shared references corroborate an uncited edge
    return round(min(1.0, conf), 3)


def _tier(confidence: Optional[float], provenance: Sequence[str]) -> str:
    """Map (confidence, provenance) to a tier. Similarity-only never exceeds Candidate.
    `High` requires triangulation — a citation *and* LLM confirmation; a citation or a
    coupling signal alone reaches at most Medium."""
    if confidence is None:
        return "Weak"
    has_citation = "citation" in provenance
    has_coupling = "co-citation" in provenance or "bibliographic-coupling" in provenance
    has_llm = "llm" in provenance
    if has_citation and has_llm and confidence >= 0.60:
        return "High"
    if (has_citation or has_coupling) and confidence >= 0.45:
        return "Medium"
    if confidence >= 0.40:
        return "Candidate"
    return "Weak"
