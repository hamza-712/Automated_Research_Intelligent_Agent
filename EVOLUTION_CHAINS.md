# ARIA — Evolution Chains: Reliability Design & Sprint Plan

This document captures the methodology and the forward plan for ARIA's research
**evolution chains** — the project's core novelty. It exists because a chain is not a
neutral fact but an *interpretive claim*, and the difference between a credible tool and
a misleading one is entirely in how that claim is made, qualified, and evidenced.

It doubles as raw material for the dissertation's "critical evaluation" and "future work"
sections. The current chain implementation is described in `DESIGN_LOG.md` (Step 9); this
document is the *next* iteration.

---

## 1. The core distinction: relatedness vs. lineage

Two claims look the same on a chain edge but are completely different in kind:

- **Relatedness** — "A and B are about the same thing." Embeddings answer this *well*.
- **Lineage** — "A descended from / built on B." Embeddings answer this *barely at all*.

ARIA today draws an edge from embedding **similarity** and orients it purely by **time**
(older = ancestor). That makes every edge an assertion of *lineage* backed only by
evidence of *relatedness* plus a date. A high-similarity, B-older-than-A edge is equally
consistent with:

1. A genuinely built on B but never cited it (a *useful* discovery — citation graphs miss it);
2. A and B independently solved the same problem (**parallel / convergent** work);
3. both descend from a common ancestor C;
4. the dates are wrong (B built on a preprint of A).

**Honest confidence today:** relatedness — medium/high; "A built on B" — *low; it is a
hypothesis, not a finding.* The goal of the work below is to keep the valuable discovery
power of similarity while making the lineage claim **honest, typed, evidenced, and
confidence-scored**.

---

## 2. The three reliability problems

1. **Uncited-but-real links.** Similarity surfaces relationships citations miss — valuable,
   but it cannot tell derivation from parallel work. Fix: treat similarity-only edges as
   *candidates*, add **"parallel/independent"** as a first-class relation type, and have a
   reasoner adjudicate.
2. **Cited-but-not-really.** A citation is not proof of extension — many are perfunctory
   background. Citation-*intent* classification tells you the *stated* role; whether A
   *substantively* extends B lives in the methods/experiments, not the abstract. So
   citations both over-claim (perfunctory) and under-represent (missing-but-real).
3. **Chains are interpretive.** An evolution chain is a hypothesis. The rigorous move is to
   present it *with evidence and calibrated confidence*, never as ground truth. A system
   that says "medium confidence: similarity-only, likely parallel" is more credible than
   one that confidently draws a wrong arrow.

**Conclusion:** no single signal is truth. Reliability comes from **triangulation +
explicit uncertainty + human verifiability**.

---

## 3. Design principles for trustworthy chains

- **Triangulate signals.** Citation edge (high precision for awareness/use) + embedding
  similarity (recall — finds uncited links) + LLM verification (type + explanation).
- **Provenance on every edge.** Make explicit *why* the link exists: `cited`, `co-cited`,
  `bibliographic-coupling`, `similarity-only`, `llm-judged`.
- **Calibrated confidence, in tiers.** High / Medium / Candidate — and render the tier, so
  an unverified inference is never shown as a fact.
- **Explain, don't just label.** Each edge carries a grounded one-liner of *what changed*
  ("LightGBM replaces XGBoost's exact greedy split-finding with histogram binning + leaf-wise
  growth → faster on large data"). This is the actual value of a critical review.
- **Human-in-the-loop.** ARIA proposes a *hypothesis chain with evidence*; the researcher
  confirms. A discovery/structuring aid, not an oracle (also the correct AI-transparency stance).
- **Validate against ground truth.** Reconstruct *known* lineages and report precision by tier.

### Target edge schema (what each link should carry)

```
RelationVerdict:
  relation_type : extends | improves | applies | compares | contradicts | parallel | unrelated
  explanation   : grounded one-line description of what changed
  confidence    : 0.0–1.0  (mapped to High / Medium / Candidate)
  provenance    : list of {cited, co-cited, bibliographic-coupling, similarity, llm}
  direction_basis : citation | temporal   (temporal = inferred, flag as weaker)
```

---

## 4. The sprint plan (Phase 2 — Chain Reliability)

Builds on the completed Sprints 1–4. Each sprint stays within the project's constraints:
local-first, Gemini free-tier-aware (budget guard + Gemma fallback), and fully
offline-testable (fakes for LLM/network/models).

### Sprint 5 — Honest, explained, confidence-scored edges *(Option A)* ✅ done
The cheap, high-credibility win: make existing edges honest without new data sources.
*Delivered:* `RelationVerdict` + extended `ChainNode`; `ChainBuilder.verify_edges()`
(LLM types + explains, incl. `parallel`/`unrelated`); `_edge_confidence`/`_tier` with the
similarity-only→Candidate ceiling; dashboard rendering; the **Dataset** dimension. Verified
live (XGBoost→LightGBM stays *Candidate* with a grounded explanation). See DESIGN_LOG Step 15.

- **`RelationVerdict` model** + extend `ChainNode` with `relation_type`, `explanation`,
  `confidence`, `provenance`, `direction_basis`.
- **LLM relation-typing** (`ChainBuilder.label_relations`, currently optional → integrated):
  read both abstracts, return `{type, explanation, confidence}`; add **parallel/unrelated**
  as types; budget-managed (1 call/edge, capped, cached in SQLite, Gemma fallback).
- **Confidence v1**: combine similarity magnitude + LLM self-confidence; tier to
  High/Medium/Candidate. Similarity-only edges are tagged `provenance=[similarity]`,
  `direction_basis=temporal`, and never exceed "Candidate".
- **Dashboard**: render type + explanation + confidence tier badge + provenance; visually
  distinguish *candidate* (similarity-only) from corroborated edges.
- **Tests**: verdict schema, tiering logic, prompt assembly — offline with `FakeLLM`.

*Outcome:* edges stop asserting unproven lineage and start offering an evidenced hypothesis.

### Sprint 6 — Citation grounding + scientific embeddings *(Option B — substantive contribution)* ✅ done
Ground edges in real citation data and stronger representations.

- **Semantic Scholar references** ✅: `fetch_references` pulls each paper's reference list
  with S2's `intents` (background/methodology/result), `isInfluential`, and `contexts`.
  `build_citation_index` reduces these to intra-set citation edges (matched on paperId/arXiv/
  DOI). Parent selection prefers the **most recent cited predecessor** (best proxy for the
  immediate ancestor); such an edge carries `direction_basis="citation"` — evidenced, not
  inferred.
- **Substantive vs perfunctory** ✅: a methodology/result or influential citation is
  `provenance=[...,"citation"]`; a background-only mention is `"citation-weak"` and cannot,
  alone, exceed Candidate. (Recency drives *which* edge; intent drives its *confidence*.)
- **Bibliographic coupling** ✅: `build_coupling_index` counts shared references; ≥3 shared
  lifts an otherwise similarity-only edge to Medium (`"bibliographic-coupling"` provenance).
  (Co-citation deferred.)
- **Confidence v2** ✅: `cited + substantive + LLM-confirmed` → High; citation *or* coupling
  alone → Medium; similarity-only → Candidate; `unrelated`/below-floor → collapse.
- **SPECTER embeddings** ✅: configurable via `EMBEDDING_MODEL`; benchmarked vs MiniLM on the
  gold corpus (`scripts/baseline_chains.py --embedder allenai/specter`). MiniLM stays the safe
  default — SPECTER over-connects a mixed corpus at the shared threshold (needs calibration).
- **Tests** ✅: reference parsing (mocked HTTP), citation-index/coupling matching, most-recent
  selection, substantive→confidence, tiering, and an offline orchestrator grounding path.

*Outcome (measured):* object-detection reconstruction 0.67 → **1.00**; combined exact-parent
0.60 → 0.65 (MiniLM) / 0.55 → 0.70 (SPECTER). Edges are now backed by citations where S2 has
them, degrading gracefully to similarity where it doesn't. Full before/after in DESIGN_LOG
Step 17.

> **Superseded by Sprint 7 (Step 18).** These gains were measured on the 3 *linear* CS
> lineages. On the enlarged 9-lineage corpus, which includes *branching* lineages, the
> citation-*override* rule regressed (0.69 → 0.50) by collapsing sibling trees into chains, and
> was replaced by **grounding + rescue**: citations certify/rescue the similarity pick but never
> move it. Net accuracy then equals structural; citations' value is *evidence + confidence*, not
> better selection. Reliable direction is a claim-reasoning problem (Deep Search).

### Sprint 7 — Validation, calibration & expert study *(Option C — rigour)* ✅ done
Prove reliability rather than assert it — and correct Sprint 6 where the evidence demanded it.

- **Known-lineage benchmark** ✅: grown to **9 lineages / 36 papers** (CS + physics/biology/
  law/religion/humanities + optimizers + GANs). `evaluate_chain_vs_gold` reports exact-parent,
  lineage-membership, edge P/R/F1 and root accuracy; the branching lineages are what exposed
  the citation-override regression → the **grounding + rescue** correction (see §4 Sprint 6 note
  and DESIGN_LOG Step 18).
- **Threshold calibration** ✅ (`scripts/calibrate.py`): per-embedder sweep. **MiniLM → 0.40**
  (now the calibrated default); **SPECTER has no workable absolute threshold** (over-connects at
  every value — needs rank-based linkage, future work).
- **Tier reliability** ✅ (`evaluate_tier_reliability`): Weak 0.56 < Candidate/Medium ~0.80 —
  tiers separate Weak from the rest; Medium vs Candidate needs the LLM **High** tier + weight
  recalibration (future).
- **ROUGE-L** ✅ (`rougeL`, order-sensitive) alongside ROUGE-1.
- **3-evaluator questionnaire** ✅ (`aria/questionnaire.py`): Likert sheet over summaries + edges,
  inter-rater agreement, and **tier-trust** (does human trust track our tiers?); an LLM stand-in
  can act as one rater. Human study is the remaining write-up task.
- **Citation-intent on `contexts`** *(deferred)* → folded into Deep Search Level 1/2
  (`DEEP_SEARCH.md`), since reliable direction needs claim-level reasoning, not just intent labels.

*Outcome:* defensible, reportable evidence — including the honest finding that citations *ground*
rather than *reorder* chains, and that some reliability (direction, Medium/Candidate separation)
is genuinely future work, not yet achieved.

---

## 5. Proposal-alignment track (parallel, small)

Independent of the chain work, to match `COM777_Proposal_ARIA.docx`:
- Add the **Dataset** dimension to `PaperSummary` (six dimensions, not five).
- **ROUGE-L** in the evaluation harness (folded into Sprint 7).
- **Task-submission** on the dashboard (a topic → triggers a run) + optional **HTMX**.

---

## 6. Constraints honoured throughout

- **Gemini free tier (~12/day, 5/min):** LLM relation-typing and intent classification are
  capped, cached, and fall back to local Gemma via the budget guard. Chains still build
  fully **offline** (similarity + time) when no LLM is available — the LLM only *enriches*.
- **Local / D-drive:** embeddings (incl. SPECTER2) and ChromaDB stay local on the P2000 / D.
- **Testability:** every new unit is offline-tested with fakes; heavy/live paths stay behind
  demos and `RUN_MODEL_TESTS`.

---

## 7. Prioritisation guidance

If timeline is tight, **Sprint 5 + the known-lineage benchmark from Sprint 7** are the
minimum that turns the chains from "confident but unproven" into "honest and validated" —
the core dissertation contribution. Citation grounding (Sprint 6) and the expert study are
the depth that lifts the grade. SPECTER2 and citation-intent are the most impressive but
also the heaviest; stage them last.
