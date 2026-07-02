# ARIA — Deep Search (design note, FUTURE WORK — not implemented)

> Status: **design only.** Nothing here is built yet. This document records the intended
> design so the dissertation can present it as a considered future direction, and so a
> later implementer inherits the reasoning rather than a blank page. The shipped system
> (Sprints 1–6) implements only **Level 0**, and most of **Level 1** already exists as the
> Sprint 5 edge-verification path.

---

## 1. Why a separate "deep search" mode

The daily agent must stay fast, cheap, and within the Gemini free tier (~12 requests/day).
So its chains are built from **cheap signals** — embedding similarity, publication order, and
citation arrows (Sprint 6). Those establish *relatedness* and *awareness*, but not the thing
a literature reviewer actually wants: the **logical derivation** — *which specific claim of the
parent the child carries forward, and what it changed.*

Recovering that requires reading and reasoning about the papers' **claims**, which is
expensive and slow. It should therefore be:

- **Opt-in, never automatic.** The researcher explicitly asks to "deep search" a topic, a
  paper, or an existing chain.
- **Contract-bearing.** Before running, the system estimates scope and warns plainly: *"this
  may take minutes, hours, or even days — proceed?"*
- **Tiered.** Accuracy and cost trade off continuously; the researcher chooses where on that
  curve to sit.

The core reasoning design (structured claim extraction → grounded pairwise derivation
judgment → recall/rerank split, with quote-or-it-didn't-happen grounding) is described in
`EVOLUTION_CHAINS.md`; this note is about **how to stage and operate it**.

---

## 2. The depth/cost ladder

Each level reads more, reasons harder, grounds more strictly, and costs more time.

### Level 0 — Instant *(built)*
- **Reads:** title+abstract embeddings, publication dates, S2 references (+intent).
- **Method:** similarity + temporal direction + citation-aware parent (the shipped builder).
- **Scope:** the whole fetched set.
- **Grounding:** provenance tags + confidence tiers; no claim reasoning.
- **Output:** the honest hypothesis chain (Candidate / Medium / High).
- **Time:** seconds. **Cost:** no LLM (or cache hits).

### Level 1 — Verify *(mostly built: Sprint 5 `verify_edges`)*
- **Reads:** abstracts + the S2 **citation-context sentence** for cited edges.
- **Method:** an LLM (local Gemma) labels each *already-selected* edge — relation type,
  one-line explanation, confidence — and downgrades perfunctory (`citation-weak`) edges using
  the context sentence.
- **Scope:** existing edges only; no re-selection.
- **Grounding:** the explanation must reference the citation context when present.
- **Output:** typed, explained edges.
- **Time:** minutes. **Cost:** mostly Gemma.

### Level 2 — Derive *(future)*
- **Reads:** abstracts + citation contexts → a **structured claim record** per paper
  (`object_of_study`, `approach`, `core_findings`, `assumptions`), cached.
- **Method:** for each paper take the top-K candidate parents (similarity + citations) and run
  a **grounded derivation judgment**: quote the parent claim built on, the child claim that
  extends it, and the delta ("adds finding G, holding P's method, on new study Y"); classify
  the relation, with `independent` a first-class option. May **re-select** the parent to the
  best-grounded candidate. Cross-check: distrust an asserted derivation backed by neither a
  citation nor a shared method.
- **Scope:** top-K candidates per paper.
- **Grounding:** *no quotable claim link → no derivation asserted* (falls back to a Level-1 label).
- **Output:** an **evidenced derivation report** per edge (carried-forward claim, delta,
  quotes, confidence, independence flag).
- **Time:** tens of minutes → hours (scales with set size × K). **Cost:** Gemma in bulk,
  Gemini reserved for ambiguous/high-value pairs; **budget-paced** (pause at quota, resume
  next day).

### Level 3 — Deep *(future)*
- **Reads:** **full text** (arXiv / open-access PDFs) — methods and results, not just the
  abstract; a fuller claim graph; citation contexts in both directions.
- **Method:** multi-pass — extract claims from full text, reason about derivation, then a
  **second-pass self-check**; reconcile conflicting evidence (citation says X, claims say Y);
  surface **uncited-but-real** derivations found by claim matching; report confidence with
  explicit dissent.
- **Scope:** an expanded candidate set (not just top-K), optionally traversing the citation
  graph a hop or two beyond the fetched set to pull true ancestors the query missed.
- **Grounding:** quoted full-text claims; a **human-in-the-loop review queue** for high-stakes
  edges.
- **Output:** a reviewed, full-text-grounded lineage with per-edge evidence dossiers.
- **Time:** hours → days. **Cost:** heavy; paced across days under the Gemini cap; Gemma for bulk.

### Level 4 — Exhaustive / corpus-expanding *(aspirational)*
- Goes beyond the fetched set entirely: recursively pulls cited/citing papers, reads them, and
  reconstructs a claim's **full ancestry** across the literature — including uncited-but-real
  links discovered by claim matching over a large pool. The "assistant that reads the whole
  subtree." Days and up; really a research programme, not a feature.

---

## 3. What makes it accurate (cross-cutting mechanics)

1. **Explicit trigger + scope estimate + consent.** The system estimates the candidate-pair
   count and wall-clock/quota cost and states it ("~E pairs, est. ~2h, Gemini-paced over ~2
   days"), then asks to proceed. Deep search never starts itself.
2. **Async, checkpointed, resumable, cancellable.** Every claim record and verdict is
   persisted as it is produced; a resume never recomputes cached work; partial results are
   always viewable; the job can be cancelled. This is precisely what makes a multi-day run
   acceptable — it is a background job, not a blocking call.
3. **Budget is the pacing knob.** The honest reason a job can legitimately take *days* is the
   ~12/day Gemini cap. Deep levels run mostly on local Gemma, reserve Gemini for the hardest
   judgments, and **sleep until the next day's quota** when exhausted. Deep search *is*
   budget-paced.
4. **Grounding rigour scales with level.** Higher levels demand quoted-claim evidence, and L3+
   demands human confirmation. A tier reaches **High** only with claim grounding *and*
   corroboration (citation or coupling).
5. **Caching compounds.** Claim records are paper-stable, so overlapping or repeated deep
   searches get cheaper over time — the extracted-claim corpus is an asset that grows.
6. **"Independent" is a rewarded verdict.** The reasoner is designed and evaluated so that
   reporting "no derivation found — likely parallel work" scores as well as finding a real
   link. This is the primary defence against LLMs confabulating plausible-but-false lineages.

---

## 4. Honest limitations (to state, not hide)

- **Confabulation is the central risk.** Asked "how does B build on A?", an LLM will invent a
  story even for independent work. Grounding (quote-or-nothing), a rewarded `independent`
  option, and citation cross-checks mitigate but do not eliminate it — hence human review at L3.
- **Abstracts are often insufficient;** the real dependency lives in methods/results (→ L3
  full text). The live path (L1–L2) is therefore explicitly *partial*.
- **Validation is itself research.** Whether a claimed derivation is *correct* must be checked
  against the known-lineage gold corpus and a human/expert study — the same instruments the
  project already builds for chain evaluation.

---

## 5. Relationship to the current system

- **L0** ships. **L1** is largely the Sprint 5 `verify_edges` path plus the S2 citation context.
- **L2+** are future work and are *not* on the current sprint plan; they would build on the
  Sprint 6 citation grounding and the Sprint 7 gold-corpus validation.
- Nothing in this note changes the daily agent's default behaviour, which stays at L0 —
  fast, cheap, and quota-safe.
