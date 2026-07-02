# ARIA — Design Log & Self-Analysis

A running record of *what* was built, *why* each design decision was made, and a
*self-analysis* after each step (what's good, what could be better, what I'd
improve next). This doubles as raw material for the COM777 report's "design
rationale", "testing & validation", and "critical evaluation" sections.

> **Execution status.** Sprints 1–3 (and the Sprint 4 CLI + evaluation harness) have
> now been executed end to end on the target machine (Windows, P2000, local Gemma via
> Ollama). The full offline `pytest` suite passes (**106 passed, 1 skipped** — the skip
> is the real-embedding test behind `RUN_MODEL_TESTS`), the real embedding model and
> ChromaDB are verified, and the live pipeline + agent demos produce sensible output.
> The earlier **[needs live run]** flags are now resolved; what each live run actually
> showed is recorded in "Testing evidence" near the end of this log.

---

## Architecture at a glance

Five layers, each depending only on the ones below it:

```
Output        FastAPI dashboard (api.py) · CLI (cli.py) · evaluation (evaluation.py)
Intelligence  query expansion · summariser · chains · comparison   <- LLM layer
Orchestrator  the agent loop (orchestrator.py)
Storage       SQLite (metadata) · ChromaDB (vectors) · seen-memory
Ingestion     arXiv · Semantic Scholar fetchers
```

Cross-cutting: **config** (typed settings) and the **LLM layer** (Gemini → Gemma
fallback) are used by every intelligence module.

**Guiding decision:** the `Paper` model with a stable `uid` is the spine. Dedupe,
SQLite keys, ChromaDB ids and (later) graph nodes all key off `uid`. Get that one
abstraction right and every later module stays simple.

---

## Step 1 — Config (`aria/config.py`)

**What.** A frozen dataclass `Settings` loaded from `.env`, exposing typed fields
and derived paths (`db_path`, `chroma_path`, `seen_papers_path`).

**Why these choices.**
- *Frozen dataclass over a dict*: settings become typed, IDE-discoverable, and
  immutable, so no module can accidentally mutate global config at runtime.
- *Defaults that work offline*: fetchers and storage run with an empty `.env`;
  only LLM calls need a key. This keeps the offline test suite key-free.
- *Paths derived from one `data_dir`*: pointing `ARIA_DATA_DIR` at `D:` keeps
  everything (DB, vectors, memory) off the space-constrained C drive — a real
  constraint on the target machine.

**Self-analysis.** Good: single source of truth, easy to test. Weakness: reads env
once at import, so tests that need different settings must inject paths directly
(which they do via constructor args). *Improvement candidate:* add a
`Settings.from_env()` classmethod and pass `settings` explicitly instead of a
module global — cleaner for testing, but a bigger refactor than the project needs
right now. Deferred.

---

## Step 2 — Data models (`aria/models.py`)

**What.** Pydantic v2 schemas: `Paper`, `PaperSummary`, `ChainNode`,
`ComparisonResult`, plus `Paper.uid` / `Paper.embedding_text()`.

**Why.**
- *`uid` prefers a real identifier (DOI → arXiv id → source id) and falls back to
  a normalised-title hash.* This means the same paper arriving from arXiv and
  Semantic Scholar collapses to one record — essential for honest dedupe.
- *Fixed summary dimensions* (problem/method/results/limitations/future) make
  summaries **comparable**, which the comparison module and evaluation depend on.
- *`field_validator` strips whitespace* so dirty source data doesn't break dedupe.

**Self-analysis.** Good: title-hash dedupe is the cheapest thing that handles the
cross-source case. Weakness: title-hash is exact-after-normalisation, so
"Deep Learning" vs "Deep-Learning" (punctuation) would not collapse. *Improvement
candidate:* normalise punctuation too, or add fuzzy title matching — but that
risks false merges, so I kept it conservative. Tested in `test_models.py`.

---

## Step 3 — LLM layer (`aria/llm/`)

**What.** A provider abstraction (`LLMProvider`) with `GeminiProvider`,
`OllamaProvider` (your local Gemma), and `FallbackLLM` that tries providers in
order. `get_llm()` builds the chain: Gemini first, Gemma second.

**Why this is structured the way it is.**
- *Interface + implementations*: every intelligence module depends only on
  `LLMProvider`, never on Gemini or Ollama directly. Swapping or adding a backend
  touches nothing downstream — this is the dependency-inversion that makes the
  "use Gemma when Gemini runs out" requirement a one-line config concern.
- *Quota detection is explicit*: `looks_like_quota()` matches signatures like
  `429` / `resource_exhausted` / `quota`. On a quota error the provider is
  **permanently demoted** for the run (no point retrying an exhausted key); on a
  *generic* error we try the next provider but don't demote (could be transient).
- *Structured output lives in the base class*: prompt-for-JSON → strip fences →
  parse → validate → retry. Each provider only implements `generate()`. This means
  Gemma gets validated structured output for free, even though Ollama has no native
  JSON mode.
- *Lazy SDK imports*: `google-genai` is imported only when Gemini is built, so a
  machine with only Ollama still imports ARIA cleanly, and vice versa.

**Self-analysis.** Good: clean separation; the fallback is genuinely automatic and
unit-tested with scripted providers. The structured-retry loop is the right place
for robustness because *every* LLM feature flows through it. Weaknesses:
(1) quota detection is string-matching, which is brittle if Google changes error
text — *improvement:* also catch the SDK's typed exception class once confirmed
on a live run **[needs live run]**. (2) No token-budget accounting yet — ARIA
can't *predict* exhaustion, only react to it. *Improvement candidate:* a simple
per-day call counter that proactively prefers Gemma past a threshold. Deferred to
Sprint 3 once real usage numbers exist. Tested in `test_llm.py`.

---

## Step 4 — Fetchers (`aria/fetchers/`)

**What.** `ArxivFetcher`, `SemanticScholarFetcher`, a `Fetcher` ABC, and
`merge_dedupe()`.

**Why.**
- *One normalised `Paper` out of every source* keeps the orchestrator
  source-agnostic.
- *Sort arXiv by submission date* — a daily monitor wants newest first.
- *Semantic Scholar adds citation counts*, reused later for ranking and chain
  direction (older/more-cited → newer/improving).
- *`merge_dedupe` keeps the richer record* (more citations, longer abstract) when
  the same paper appears twice.
- *Per-record try/except*: one malformed API record is skipped, not fatal — a
  daily pipeline must be resilient to dirty data.

**Self-analysis.** Good: resilient, well-isolated, network logic is thin.
Weakness: no rate-limit backoff on Semantic Scholar (it 429s without a key under
load). *Improvement candidate:* add the same exponential-backoff wrapper used for
Gemini, or a small sleep between queries. Will matter once query expansion fans
out to many queries — flag for Sprint 3 hardening. Logic tested offline in
`test_fetchers.py`; live fetch is `demos/demo_fetchers.py` **[needs live run]**.

---

## Step 5 — Storage & memory (`aria/storage/`)

**What.** `Database` (SQLite, one file on D drive, stores papers + summaries) and
`SeenMemory` (JSON set of uids already shown to the user).

**Why two stores.**
- *SQLite = the full archive*; *SeenMemory = "have I told the user yet?"*. These
  have different jobs and lifetimes, so conflating them would make "reset what the
  user has seen" also wipe the archive. Separation keeps each operation safe.
- *`upsert` refreshes citation_count but never clobbers a summary* — re-ingesting
  a paper shouldn't destroy work already done.
- *JSON for memory* is fine for single-user scale and is trivially inspectable.

**Self-analysis.** Good: clean separation, idempotent writes, fully unit-tested
with temp paths. Weakness: SeenMemory loads the whole set into RAM — fine for tens
of thousands of papers, not for millions, but that's far beyond this project's
scale. *Improvement candidate:* if it ever grows, move "seen" into a column/table
in SQLite. Not worth it now. Tested in `test_storage.py`.

---

## Step 6 — Embeddings (`aria/embeddings.py`)

**What.** `Embedder` (sentence-transformers, MiniLM by default) + a pure-Python
`cosine_similarity`.

**Why.**
- *Local embeddings on the P2000*: MiniLM is ~80MB and runs in well under 2GB
  VRAM, so this is zero-cost and rate-limit-free — the right place to spend the
  local GPU rather than on a struggling local LLM.
- *Normalised embeddings* so dot product == cosine, which ChromaDB and the chain
  builder can exploit.
- *Lazy model load, cached on the instance*: loading weights is the expensive
  part; do it once.
- *Return plain lists, not numpy*, at the boundary so callers don't inherit a hard
  numpy dependency.

**Self-analysis.** Good: cheap, local, the similarity helper is unit-tested
without any model download (toy embedder). Weakness: MiniLM is general-purpose;
scientific text might benefit from a domain model (e.g. SPECTER2 for papers).
*Improvement candidate:* make the model swappable (already is, via `EMBEDDING_MODEL`)
and benchmark SPECTER2 vs MiniLM on chain accuracy during evaluation — a nice
result to report. Pure-Python cosine tested in `test_embeddings.py`; real model
behind `RUN_MODEL_TESTS` **[needs live run]**.

---

## Step 7 — Vector store (`aria/vector_store.py`)

**What.** `VectorStore` over ChromaDB (persistent, on D drive). Upserts papers
with our own embeddings; `search()` and `similar_to_uid()`.

**Why.**
- *Persistent local Chroma* — no server, no cloud, survives restarts; everything
  stays on D.
- *We pass our own embeddings* (from Module 5) instead of letting Chroma embed, so
  one model is used everywhere and the GPU is used exactly once per paper.
- *uid as the Chroma id* makes re-adding idempotent (upsert).
- *cosine space* matches the normalised embeddings.

**Self-analysis.** Good: thin, idempotent, the chain builder can lean on
`similar_to_uid` directly. Weakness: `similar_to_uid` fetches the stored embedding
then re-queries — two round trips. Fine at this scale. *Improvement candidate:*
batch the embedding fetch when scoring many seeds in Sprint 3. Tested in
`test_vector_store.py` (auto-skips if chromadb absent) **[needs live run to
confirm Chroma API shape on the installed version]**.

---

## Step 8 — Query expansion (`aria/intelligence/query_expansion.py`)

**What.** `QueryExpander.expand(topic)` → seed + LLM-suggested related queries,
optionally filtered by embedding relevance/redundancy.

**Why this is a real contribution, not "ask for synonyms".**
- *Two-stage*: LLM proposes candidates (related techniques, successor methods,
  application areas), then an **embedding filter** drops off-topic candidates
  (too far from the seed) and near-duplicates (too close to each other). The
  result is a query set that is both relevant and diverse — controllable via two
  thresholds.
- *Seed always included, first*; dedupe is case-insensitive so the model echoing
  the seed back doesn't duplicate it.
- *Never crashes the pipeline*: if the LLM fails, it falls back to the seed alone.

**Self-analysis.** Good: the semantic filter is the differentiator and is
unit-tested with a deterministic toy embedder. Weakness: thresholds
(`min_relevance`, `max_redundancy`) are hand-picked; they should be tuned on real
data. *Improvement candidate:* during evaluation, sweep thresholds and report
precision/recall of expanded queries against a hand-labelled set — strong evidence
for the report. Tested in `test_query_expansion.py`.

---

## Step 9 — Summariser (`aria/intelligence/summariser.py`)

**What.** `Summariser.summarise(paper)` → validated `PaperSummary` across fixed
dimensions, framed for G-Research relevance; `summarise_many` is failure-tolerant.

**Why.**
- *Fixed dimensions* (not free prose) so outputs are comparable downstream.
- *Client framing in the prompt* (time series / ensembles / financial modelling)
  ties summaries to the actual consulting client — directly addresses the
  supervisor's "who is your client?" feedback at the system level, not just on
  paper.
- *Validated JSON* means a bad LLM response can never corrupt the SQLite store.
- *"Be critical, not promotional; say what cannot be assessed"* — pushes back on
  the usual LLM tendency to oversell, which matters for an analysis tool.

**Self-analysis.** Good: robust, comparable, client-aware; batch path tolerates
single failures. Weakness: summary quality is unmeasured so far — the rubric wants
validation. *Improvement candidate (Sprint 4):* an evaluation harness scoring
summaries against author abstracts (e.g. ROUGE for overlap + a small human/LLM
rubric for faithfulness), with 3 evaluators as in the proposal. Tested offline in
`test_summariser.py`; live quality is `demos/demo_pipeline.py` **[needs live run]**.

---

## Step H — Hardening before Sprint 3 (ingestion + quota)

Before stacking the agent loop on top, two gaps surfaced by the first live runs were
closed, because the orchestrator amplifies both.

**Semantic Scholar backoff + rate limiting.** The unauthenticated S2 endpoint 429s
immediately, and the orchestrator fans one expansion out to many queries, so this
would have been constant. Added exponential backoff that honours `Retry-After` and,
once the API key arrived (1 req/sec cumulative), a process-wide rate limiter
(class-level clock shared by all instances) spacing requests just over 1s. The
fetcher still degrades to `[]` after the retry budget — a daily run must never die on
one source. *Self-analysis.* The shared clock is the right model because the limit is
per-key, not per-instance; the weakness is that it is process-local, so two ARIA
processes could still collide — fine for a single daily job. Tested in
`test_fetchers.py` (spacing + retry/give-up with a mocked `requests`).

**Proactive Gemini budget (`llm/budget.py`).** The free tier is ~12 requests/day and
5/min. Reacting to a 429 wastes a call; instead `DailyBudget` persists a per-day count
to one JSON file on D and the provider raises `QuotaExceededError` *before* the cap is
breached, so the fallback chain switches to Gemma proactively. It also spaces calls
under the per-minute limit. This is the "proactive token budgeting" improvement that
Step 3 deferred — promoted to real code once the true limits were known.
*Self-analysis.* Good: the daily job is a fresh process, and a file-backed count is
the simplest thing that survives restarts. Weakness: the count is ARIA's own and does
not see calls made outside ARIA; a conservative `GEMINI_DAILY_BUDGET` leaves headroom.
Tested in `test_budget.py`.

**Minor:** fixed the sentence-transformers v5 `get_embedding_dimension` rename
(kept the old name as a fallback).

---

## Step 9 — Research-chain builder (`aria/intelligence/chain_builder.py`)

**What.** `ChainBuilder.build(papers)` → a NetworkX DiGraph linking each paper to the
earlier paper it most plausibly descends from; plus `to_chain_nodes`, `roots`,
`main_path`, and a text renderer.

**Why this design.**
- *Deterministic core, no LLM.* Direction comes from time (year, then citation_count
  as a tie-break); strength comes from local embedding similarity. Keeping the LLM out
  of the core means the chain is reproducible, offline-testable, and costs zero quota —
  the scarce Gemini calls are spent on summaries, not on graph edges.
- *One ancestor per node* yields a forest, the natural shape of an evolution chain, and
  because edges only ever point from an earlier index to a later one the graph is
  *guaranteed acyclic* — no cycle-detection needed.
- *Undated papers sort as leaves* so a missing date never lets a paper wrongly parent a
  dated classic.
- *Optional LLM relation labels* (`extends`/`improves`/…) refine the cheap similarity
  heuristic, but the orchestrator calls them only within budget.

**Self-analysis.** Good: the acyclicity-by-construction argument is clean, and the
controlled-embedder test pins the exact lineage. Weakness: "best earlier paper" is
greedy and local — a genuinely branching field is flattened to one parent each.
*Improvement candidate:* allow top-k parents above a stricter threshold to model
convergence, and weight `main_path` by similarity rather than hops. Deferred; the
single-parent forest is the clearest thing to render and evaluate first. Tested in
`test_chain_builder.py`.

---

## Step 10 — Comparative-analysis framework (`aria/intelligence/comparator.py`)

**What.** `Comparator.compare(papers, summaries)` → a `ComparisonResult` (a
dimension×paper table) plus a synthesised list of key differences; `render_markdown`.

**Why.**
- *The table is free.* Its dimensions are exactly the summariser's fields, so building
  the grid is a re-shaping of work already done — no per-paper LLM call. This is the
  payoff of fixing the summary schema back in Step 2/8.
- *One call for the insight.* The only part that needs reasoning — "what actually
  differs?" — is a single structured call over the assembled table, and it degrades to
  an empty list if the LLM is unavailable, so a comparison is always produced.

**Self-analysis.** Good: cheap, robust, and the structured output stays comparable.
Weakness: differences are free text, not scored — fine for a digest, thin for
evaluation. *Improvement candidate (Sprint 4):* a rubric scoring how well the
differences are grounded in the summaries. Tested in `test_comparator.py`.

---

## Step 11 — Orchestrator (`aria/orchestrator.py`)

**What.** `Orchestrator.run_daily(seed)` runs the whole loop — expand → fetch → archive
→ embed → find-new → summarise → chain → compare — and returns a `DailyDigest`
(persisted as JSON on D). `render_digest_markdown` turns it into a readable report.

**Why.**
- *Resilience first.* Every stage is wrapped; a failure is appended to `digest.notes`
  and the run continues. A daily monitor that crashes on one bad API record is useless;
  a partial digest still has value.
- *Frugality.* Summaries are capped and **reused from SQLite when already computed**, so
  re-seeing a paper costs no LLM call; the chain is LLM-free; the comparison is one
  call. The Gemini→Gemma fallback + budget handle the rest.
- *Full dependency injection* so the entire loop runs offline in tests with fakes — no
  network, keys, GPU, or ChromaDB (the vector store is optional and degrades to None).

**Self-analysis.** Building this surfaced a real bug the tests caught: `self.memory =
memory or SeenMemory()` silently discarded an injected **empty** memory, because
`SeenMemory` defines `__len__` and is therefore *falsy* when empty — so the orchestrator
fell back to the default-path memory. Fixed by switching every injected dependency to an
explicit `is None` check. A good reminder that `x or default()` is unsafe for any object
with `__len__`/`__bool__`. Weakness remaining: the chain is built over the bounded
fetched set each run rather than the full archive in the vector store. *Improvement
candidate:* seed the chain from related prior work via `VectorStore.similar_to_uid` so
lineage spans days, not just today's batch. Tested in `test_orchestrator.py` (full loop,
dedupe-on-second-run, cached-summary reuse, fetcher-failure resilience).

---

## Step 13 — CLI runner (`aria/cli.py`, Sprint 4)

**What.** `python -m aria run "<topic>" ...` runs the agent over one or more seeds;
`recent` and `digests` inspect the archive and saved digests. Defaults to local Gemma;
`--gemini` prefers the cloud chain; `--every HOURS` gives a simple in-process loop.

**Why.** The project's claim is *autonomous daily monitoring*, so it needs a real entry
point. Deliberately **no bespoke scheduler**: for a once-daily job, the OS scheduler
(Windows Task Scheduler / cron) pointed at `python -m aria run` is more robust than a
long-lived Python process, and adds no dependency. Argument handling is split into a
testable `build_parser()` so the CLI is unit-tested without touching the network.
*Self-analysis.* The seed list is passed on the command line; a richer setup would read
a watch-list from config. Fine for now. Tested in `test_cli.py`.

---

## Step 14 — Evaluation harness (`aria/evaluation.py`, Sprint 4)

**What.** Deterministic, dependency-free metrics over a `DailyDigest`:
- *Summary* — dimension coverage, abstract grounding (a small pure-Python ROUGE-1
  overlap between summary and source abstract), words per dimension.
- *Chain* — temporal consistency (validates the earlier-→-later invariant),
  mean edge similarity, connectivity, and longest evolutionary line.

**Why.** The rubric weights testing & validation heavily, and "it looks good" is not
evidence. These objective proxies can be recomputed on any stored digest and put numbers
in the report. ROUGE-1 is implemented in ~10 lines rather than pulling a heavy NLP
dependency — consistent with the project's lean, local ethos. The proposal's three-rater
human/LLM faithfulness study layers on top of `abstract_overlap`; the harness supplies
the objective layer it complements.
*Self-analysis.* Lexical overlap rewards copying the abstract, which a good critical
summary deliberately departs from — so `abstract_overlap` is a grounding floor, not a
quality ceiling; the human rating captures faithfulness/insight that lexical overlap
cannot. *Improvement candidate:* add an embedding-based semantic similarity alongside
ROUGE, and a small labelled set for the expansion threshold sweep. Tested in
`test_evaluation.py`.

---

## Step 12 — Dashboard (`aria/api.py`, Sprint 4)

**What.** A read-only FastAPI app over the stored `DailyDigest` JSON files: an index of
runs, a per-digest HTML view (summaries, evolution chain, key differences) with its
evaluation metrics, and a mirrored JSON API (`/api/digests`, `/api/digest/{name}`).

**Why.**
- *Read-only by design.* It serves what the agent already wrote, so it never calls an
  LLM or the network — no quota cost, nothing to break, trivially safe to expose.
- *`create_app(digest_dir)` factory.* Injecting the directory makes the whole surface
  testable offline with FastAPI's `TestClient` — the routes are exercised in the suite
  without a server, so this is real coverage, not a smoke test.
- *No template/JS dependency.* The digest is rendered to structured HTML by small pure
  functions (summary cards, the chain as a nested tree with relation/similarity badges,
  the comparison table, metric chips) with one inline stylesheet — keeping the dependency
  surface to just FastAPI/uvicorn, consistent with the project's lean ethos.
- *Path-traversal guard.* Only a bare `*.json` filename inside the digests directory is
  served, so `..`-style names are rejected; all dynamic text is HTML-escaped.

**Self-analysis.** Deliberately **minimal** (the client asked for minimal): two pages plus
a JSON API, read-only, no write actions or charts. Good: small, safe, and genuinely
covered — routes, the traversal guard, and HTML-escaping are all tested via `TestClient`,
and a live `uvicorn` smoke test rendered the real digests. Weakness: no search/filtering
across many digests yet. *Improvement candidate:* a seed/date filter on the index once
the archive grows. Tested in `test_api.py`.

---

## Step 15 — Sprint 5: honest, verified, confidence-scored edges

**What.** The chain now separates *relatedness* from *lineage*. An unverified edge is
labelled only `related`, with `provenance=["similarity"]` and
`direction_basis="temporal"` (direction is inferred, not evidenced). `ChainBuilder.
verify_edges()` reads both abstracts with the LLM and returns a `RelationVerdict`
(`relation_type` incl. **parallel/unrelated**, a one-line **explanation**, a
**confidence**); `_edge_confidence` blends similarity with the verdict and `_tier` maps
it to High/Medium/**Candidate**/Weak. Similarity-only edges are capped at *Candidate* by
construction. The dashboard renders type + tier + provenance + explanation, with a note
that similarity-only links are not verified lineage. Also added the sixth summary
dimension, **Dataset** (proposal alignment).

**Why.** The previous heuristic labelled high-similarity edges `extends` — exactly the
over-claim the critical-evaluation discussion flagged: it asserted derivation from
evidence of mere topical similarity. Sprint 5 makes the system *honest first*: it never
claims lineage it cannot support, it can decline (`parallel`/`unrelated`), and every edge
carries its evidence (provenance) and a calibrated tier. This is the foundation the
citation grounding (Sprint 6) builds on to unlock Medium/High tiers.

**Self-analysis.** Verified live: an unverified XGBoost→LightGBM edge was `related /
Candidate / [similarity]`; after Gemma verification it gained a grounded explanation and
`provenance=[similarity, llm]`, confidence 0.70→0.75, tier still *Candidate* (no citation
evidence yet — correct). Weakness observed: local Gemma sometimes returns a near-synonym
relation word ("competes"), so a `_canonical_relation` synonym map guards against losing
it to the fallback; and confidence weights are hand-set (`_edge_confidence`) — they should
be calibrated against the Sprint 7 gold set. Cost is managed: verification is capped
(`max_verify_edges`), best-effort, and skipped when no LLM is configured, so chains still
build fully offline. Tested in `test_chain_builder.py` (honest default, verify, cap,
failure, confidence, tiers, synonyms) and `test_orchestrator.py` (verification in the loop).

---

## Cross-cutting self-analysis (code quality & efficiency)

- **Consistency:** every external call (LLM, arXiv, S2, Ollama) is wrapped with
  logging + graceful failure; every LLM output is schema-validated. The codebase
  follows one set of conventions, which keeps it readable.
- **Testability:** the offline suite needs no keys, network, or GPU — fast and
  deterministic via test doubles. Heavy/integration paths are isolated behind
  `importorskip` / `RUN_MODEL_TESTS` / demo scripts.
- **Efficiency:** embeddings are computed once per paper and reused (store + chain);
  the GPU is used for embeddings, not a struggling local LLM. Lazy imports keep
  startup light.
- **Known gaps tracking:** (1) Semantic Scholar backoff — **done** (Step H);
  (2) proactive token budgeting — **done** (`DailyBudget`); (3) threshold tuning for
  expansion — *open*, deferred to the Sprint 4 evaluation; (4) summary-quality metrics —
  *open*, Sprint 4. Logged here so the open items become explicit report content rather
  than silent debt.

---

## Testing evidence (live runs)

Recorded as validation material for the report's "testing & validation" section.

- **Offline unit suite:** `106 passed, 1 skipped` (the skip is the real-embedding test
  behind `RUN_MODEL_TESTS`). Covers models, fetchers (incl. S2 backoff + rate limiting),
  storage, the LLM fallback, the budget guard, expansion, summariser, chain builder,
  comparator, the full orchestrator loop, the CLI, the evaluation harness, and the
  dashboard routes (via FastAPI `TestClient`) — all with no network/keys/GPU.
- **ChromaDB (`test_vector_store.py`):** passes on the installed **chromadb 1.5.9**.
  First live run reproduced the predicted API-shape break — `collection.get(...,
  include=["embeddings"])` returns a numpy array, so `got.get("embeddings") or []`
  raised `ValueError: truth value of an array is ambiguous`. Fixed with an explicit
  `is None or len()==0` check in `vector_store.similar_to_uid`.
- **Real embeddings:** `RUN_MODEL_TESTS=1` downloads MiniLM (to `D:/hf_cache`) and all
  embedding tests pass.
- **Live fetchers:** arXiv returns well-formed papers; Semantic Scholar 429'd when
  unauthenticated (handled by backoff → `[]`), and now uses the issued API key with
  1 req/sec pacing.
- **Live LLM:** Gemini answered both plain and structured (Pydantic-validated) calls;
  the chain reports `gemini -> ollama`.
- **Sprint 2 pipeline (`demo_pipeline.py`):** expanded a seed into queries, fetched and
  embedded papers, and produced critical, G-Research-framed summaries (it flagged
  look-ahead bias and suspicious future-dated results unprompted — the critical framing
  working).
- **Dedupe milestone (`demo_ingestion.py`):** run twice → second run reports 0 new.
- **Sprint 3 agent (`demo_agent.py`):** runs the full loop via local Gemma and writes a
  `DailyDigest` JSON with an evolution chain and a comparison table. Two things the live
  run taught us:
  - *Fallback works both ways.* Gemma could not produce a valid `_Differences` JSON
    (it returned a string where a list was required, three times), so the chain failed
    over to Gemini for that one synthesis call — which succeeded. Resilience confirmed
    in the local→cloud direction, not just cloud→local.
  - *arXiv relevance.* With `SubmittedDate` sorting, a broad query returns the newest
    papers that only loosely match (the GNN-fraud seed surfaced metamaterials and
    quantum-computing papers). The summariser correctly flagged them as irrelevant to
    G-Research — good critical framing — but it shouldn't spend summary calls on them.
    This motivated two refinements below.

### Post-demo refinements

**Embedding relevance ranking (orchestrator).** New papers are now ordered by cosine
similarity to the seed *before* the capped summaries/comparison, so the scarce LLM calls
go to the most on-topic work. It is local (no LLM cost) and reuses the existing embedder.
*Self-analysis.* This re-ranks within the fetched pool; if the pool itself is weak, the
deeper fix is arXiv relevance-sort or category filtering — logged for Sprint 4. Tested in
`test_orchestrator.py::test_new_papers_ranked_by_relevance`.

**Type-aware structured prompting (`llm/base.py`).** `generate_structured` now shows the
model a concrete JSON skeleton with the right value *types* (array vs string vs number)
and feeds the validation error back on retry. This directly targets the Gemma failure
above and makes the quota-saving local path more reliable. Tested via
`test_llm.py::test_json_skeleton_shows_value_types`.

- **CLI + Semantic Scholar key (`python -m aria run`).** A live CLI run on "ensemble
  methods for tabular data" (local Gemma) confirmed the runnable path *and* the effect of
  the now-issued S2 key + rate limiting: the corpus grew from ~8 papers (arXiv only, S2
  429ing) to **24** with S2 contributing, and the relevance ranking + chain produced a
  genuinely coherent lineage — *"Tabular Data: Deep Learning is Not All You Need" (2021)
  → "Recent deep learning methods for tabular data" (2023)* linked as **`extends`,
  sim 0.81**. `aria show` re-renders any stored digest with its metrics.
- **Evaluation metrics on a real digest.** `evaluate_digest` on a stored run reported
  `dimension_coverage = 1.0`, `abstract_overlap ≈ 0.50` (grounding), and chain
  `temporal_consistency = 1.0` — the earlier-→-later invariant verified on live data, not
  just by construction.

---

## How to validate (run on your machine)

```bash
pip install -r requirements.txt
pytest                          # offline unit tests (no keys/network/GPU)
python demos/demo_fetchers.py   # live arXiv + S2
python demos/demo_ingestion.py  # run twice -> dedupe milestone
python demos/demo_llm.py        # Gemini -> Gemma fallback
python demos/demo_pipeline.py   # full Sprint 2 end-to-end
python demos/demo_agent.py      # full Sprint 3 agent loop (local Gemma by default)
```

---

## Next: Sprint 4

Interface and evaluation: a FastAPI/HTMX dashboard over the stored `DailyDigest`s and
SQLite archive; a daily scheduler; an evaluation harness (summary quality + chain
accuracy, 3 evaluators); and the 8000-word report + reflective portfolio. The open
known-gaps (expansion threshold tuning, summary-quality metrics) fold naturally into
the evaluation work.

---

## Step 16 — Phase 0: known-lineage baseline (bracketing Sprint 6)

Before adding citations, I built a **known-lineage gold corpus** to get a *before* number
to measure Sprint 6 against (and re-use as the Sprint 7 validation set). Seven hand-curated
lineages — 3 CS/ML (boosting, word/contextual representations, R-CNN detection) plus 4
cross-domain probes (physics superconductivity, computational-biology sequence alignment,
legal privacy scholarship, social-scientific study of religion, distributional linguistics).
Each paper is resolved to a real Semantic Scholar record by arXiv id or title search, then
**verified** (title token-overlap + an author-surname gate) so nothing silently binds to an
impostor. `evaluate_chain_vs_gold()` scores the built chain on exact-parent accuracy,
lineage-membership accuracy, edge precision/recall, and root accuracy.

**Resolution is itself a finding.** Naïve title matching mis-bound five papers (e.g. the
one-word gold title *"Privacy"* matched *"Deep Learning with Differential Privacy"*; a
generic *"Theory of Superconductivity"* bound to a 1948 impostor, not BCS 1957). Adding an
author-surname gate + candidate iteration fixed all five and correctly left the two
Warren-&-Brandeis-era legal papers **unresolved** (28/30) — S2's coverage is deep in STEM,
sparse in pre-war legal scholarship. This is the graceful-degradation case (Decision 3)
made concrete.

**Baseline (MiniLM similarity + temporal only, no LLM, no citations):**

| view | exact-parent | lineage-membership | edge F1 | root |
|---|---|---|---|---|
| language models | 1.00 | 1.00 | 1.00 | 1.00 |
| boosting | 0.50 | 1.00 | 0.50 | 1.00 |
| object detection | 0.33 | 1.00 | 0.33 | 1.00 |
| physics (superconductivity) | 0.50 | 1.00 | 0.50 | 1.00 |
| biology (alignment) | 0.67 | 1.00 | 0.67 | 1.00 |
| religion | 0.50 | 0.50 | 0.67 | 1.00 |
| humanities (distributional) | 0.00 | 0.00 | 0.00 | 1.00 |
| **combined (28 papers)** | **0.55** | **0.85** | **0.58** | **0.88** |

**Headline:** similarity captures *relatedness*, not *lineage*. On the 3 tight CS lineages,
lineage-membership is a perfect 1.00 (no cross-family edges) yet exact-parent is only 0.64 —
[EVOLUTION_CHAINS.md](EVOLUTION_CHAINS.md) §1 confirmed with numbers. Every edge shows as
`related / Weak|Candidate`: Sprint 5's honesty holds — nothing over-claims lineage.

**Four failure modes, isolated by the corpus:**
1. **Seminal-hub attraction** (boosting, physics, biology). Later papers attach to the
   strongly-worded *foundational* paper rather than their immediate predecessor
   (XGBoost/LightGBM/CatBoost all hang off GBM; BLAST off Needleman–Wunsch; high-Tc off BCS).
   → *Citations disambiguate: LightGBM cites XGBoost, not just GBM.* Sprint 6's core target.
2. **Same-year direction scramble** (detection). Fast R-CNN and Faster R-CNN are both 2015;
   the `(year, −citations)` tie-break sorted Faster *before* Fast, reversing the arrow.
   → *Order on full `publicationDate`; use citation direction (Faster cites Fast).*
3. **Sparse-text disconnection** (humanities, Weber). Old papers with no abstract embed on a
   short title alone, fall below the 0.35 floor, and become isolated roots (missed edges).
   → *A data/coverage limit; honest to report. Citations may or may not rescue these.*
4. **True cross-domain bridge penalised by a partitioned gold.** In the combined run the
   system linked *Latent Semantic Analysis (1990) → word2vec (2013)* — a genuinely correct
   intellectual ancestry that our lineage labels score as contamination (the one edge that
   drops combined lineage-accuracy to 0.85 and root-accuracy to 0.88). A reminder that a
   chain is an interpretive claim: sometimes similarity's "over-linking" is insight, and the
   gold partition is the oversimplification. Discussed as a nuance, not counted as a win.

Tooling: [corpus/gold_lineages.json](corpus/gold_lineages.json),
`SemanticScholarFetcher.fetch_by_id`, `evaluation.evaluate_chain_vs_gold` (+4 tests),
[scripts/build_corpus.py](scripts/build_corpus.py),
[scripts/baseline_chains.py](scripts/baseline_chains.py). 110 offline tests pass.

## Step 17 — Sprint 6: citation grounding + scientific embeddings

The substantive sprint: make an edge follow a **real citation arrow**, not just similarity +
time. `SemanticScholarFetcher.fetch_references` pulls each paper's reference list with S2's
own `intents` (background/methodology/result, from their SciCite-trained classifier),
`isInfluential`, and `contexts` — so the "is this citation substantive or perfunctory?" check
(user Decision 1) comes largely **for free**, no extra LLM call. `build_citation_index`
matches those references back to papers in the set (by paperId/arXiv/DOI), and the builder
prefers the **most recent cited predecessor** as parent (a paper cites its whole ancestry, so
recency — not intent — identifies the *direct* ancestor; intent instead governs confidence).
Cited edges carry `direction_basis="citation"` (evidenced) vs `"temporal"` (inferred).
`build_coupling_index` adds bibliographic coupling (shared references) as corroboration, and
confidence v2 reserves **High** for citation + LLM confirmation. All wired into the
orchestrator behind `ground_citations` (guarded so offline tests make no network calls) and
surfaced on the dashboard (`cited↦` vs `inferred↦`).

**Design decision — recency over intent for *selection*.** First cut filtered candidates to
*substantive* citations before choosing the most recent. This broke Mask R-CNN: it cites both
Fast and Faster R-CNN, and if S2 tagged the Faster citation `background`, selection jumped
back to Fast. Fix: **recency selects the parent; intent only weights confidence.** With that,
the R-CNN lineage reconstructs perfectly.

**Before/after on the gold corpus** (`scripts/baseline_chains.py`):

| view | MiniLM before→after | SPECTER before→after |
|---|---|---|
| object_detection (exact-parent) | 0.67 → **1.00** | 0.67 → **1.00** |
| physics (structural exact-parent) | 0.50 | **1.00** |
| combined exact-parent | 0.60 → 0.65 | 0.55 → **0.70** |
| combined lineage-membership | 0.85 → 0.85 | 0.80 → **0.90** |
| combined root-accuracy | 0.88 → 0.88 | **0.12** → 0.12 |

**Findings.**
- **Citations fix what similarity can't** — the R-CNN lineage (seminal-hub + same-year
  scramble) goes to a perfect reconstruction once edges follow citation arrows.
- **Coverage bounds the gain.** LightGBM/CatBoost returned **0 references** from S2 (a
  title-resolved record with no parsed reference list), so boosting stays at 0.50 — citation
  grounding can only help where S2 has the data. Honest, and a clear argument for triangulation
  rather than any single signal.
- **SPECTER is a real trade-off, not a free win.** It reads hard within-domain lineages far
  better (physics 0.50 → 1.00, humanities 0.00 → 0.50) and gives the best exact-parent with
  citations (0.70), but at the shared 0.35 threshold it **over-connects a mixed corpus** —
  combined root-accuracy collapses to 0.12 (nearly every founder wrongly gets a parent) because
  SPECTER's similarity distribution sits higher. So MiniLM stays the safe default; SPECTER is a
  benchmarked option pending **per-embedder threshold calibration** (Decision 5 → Sprint 7).

Tooling/tests: `Reference` model + `fetch_references` (+ parsing tests), `build_citation_index`
/ `build_coupling_index`, citation-aware `build()` and confidence v2 (+ tests), orchestrator
`ground_citations` path (+ offline test), dashboard direction badge. 124 offline tests pass.

> **Correction (see Step 18).** The "most recent cited predecessor" selection above and the
> "0.67 → 1.00" detection numbers were measured on the 3-CS-lineage corpus, all of which are
> *linear*. Growing the gold set to 9 lineages added *branching* ones (Adam→{AdamW,RAdam},
> GAN→{DCGAN,WGAN}), where a paper cites siblings and the shared ancestor alike — and the
> recency/override rule **collapsed those trees into chains**, dropping combined exact-parent
> to 0.50. Step 18 replaces override with **grounding + rescue** (citations certify/rescue the
> similarity pick but never move it). Read Step 18 as the corrected account.

## Step 18 — Sprint 7: validation, calibration & the honest correction

Sprint 7 grew the gold set to **9 lineages / 36 papers** (adding optimizers and GANs — both
arXiv-indexed with rich references) and used it to *test* Sprint 6 rather than trust it. That
test overturned a headline.

**The correction: citations ground, they do not override.** On the enlarged corpus the
"prefer the cited predecessor" rule **regressed** — combined exact-parent 0.69 (structural) →
0.50 (override). Diagnosis: branching lineages. WGAN cites both GAN (its true ancestor) and
DCGAN (a sibling); any rule that moves the parent onto a cited paper collapses the tree into a
chain. Recency suits *linear* lineages, similarity suits *branching* ones, and **no mechanical
rule tells them apart** — that needs claim/intent-level reasoning (the Deep Search future
work). So `_select_parent` was rewritten to **grounding + rescue**: take the most-similar
earlier paper (the structural choice); if it is also cited, mark the edge citation-grounded;
only if *nothing* clears the floor but a citation exists do we rescue the link. Result: cited
accuracy now **equals** structural (0.69) with **no regression**, and ~1/3 of edges carry real
citation evidence. The honest takeaway — *citations do not improve which parent similarity
picks (similarity already finds the neighbourhood); their value is evidence, calibrated
confidence, and rescue.* Reliable **direction** remains a claim-reasoning problem.

**Threshold calibration** (`scripts/calibrate.py`, per embedder, edge-F1 primary):
- **MiniLM → 0.40** (edge-F1 0.72, root-accuracy 0.90) — a data-backed bump from the arbitrary
  0.35, now the calibrated default via `_CALIBRATED_MIN_SIMILARITY`.
- **SPECTER → no good threshold.** Its cosine similarities are high and narrow, so root-accuracy
  stays 0.10–0.20 across the *entire* 0.20–0.65 sweep — an absolute floor cannot separate
  within- from cross-lineage. SPECTER needs a rank/nearest-neighbour linkage rule (future work);
  until then MiniLM stays the default.

**Tier reliability** (`evaluate_tier_reliability`, cited, thr 0.40): Weak **0.56** <
Candidate **0.83** / Medium **0.80**. The tiers separate Weak from the rest, but Medium and
Candidate are not yet distinguished — expected, since **High** needs the LLM verification that
the offline harness doesn't run, and the confidence *weights* are still uncalibrated. Honest
partial result; weight recalibration and the High tier are report/future items.

**Also shipped:** ROUGE-L (`rougeL`, LCS-based, order-sensitive — the proposal's metric) added
alongside ROUGE-1 in `SummaryEval`; and the **3-evaluator questionnaire** (`aria/questionnaire.py`):
`build_rating_sheet` turns a digest into per-summary and per-edge Likert items, `llm_rate_sheet`
lets a local-Gemma stand-in act as one rater, and `aggregate_ratings` reports per-dimension
means, **inter-rater agreement** (fraction of rater-pairs within one point), and **tier trust**
(mean edge plausibility by confidence tier — does human trust track our tiers?). This closes the
loop with `evaluate_tier_reliability`: one asks if a tier predicts *gold correctness*, the other
if it predicts *human trust*.

Tooling/tests: `rougeL`, `evaluate_tier_reliability`, `scripts/calibrate.py`,
`scripts/corpus_lib.py`, per-embedder calibrated threshold, grounding+rescue `_select_parent`,
`aria/questionnaire.py` (+ `SummaryRating`/`EdgeRating`). 135 offline tests pass.

## Next: the write-up

Core engineering for the dissertation is done (Sprints 1–7). Remaining: the 8000-word report +
reflective portfolio, running the *human* 3-evaluator study with the questionnaire harness, and
the proposal-alignment odds and ends (dashboard task-submission / HTMX). Deep Search (claim-level
derivation) is documented as future work in `DEEP_SEARCH.md`.
