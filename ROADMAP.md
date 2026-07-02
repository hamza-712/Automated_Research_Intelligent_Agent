# ARIA — Development Roadmap

**ARIA (Agentic Research Intelligence Assistant)** — an autonomous daily
literature-monitoring and analysis system for G-Research's quantitative research
division.

## Design principles

- **Modular** — every capability is a self-contained module with one responsibility
  and its own tests/demo.
- **API-first, local-fallback** — Gemini does the heavy reasoning; when its quota
  runs out, the local Gemma model (Ollama, on the D drive) takes over automatically.
  Embeddings + vector store run locally on the P2000 / D drive. No cloud lock-in.
- **Build bottom-up** — data → fetch → store → intelligence → orchestration →
  interface. Each layer depends only on the layers below.
- **Fail loud, retry sensibly** — every external call is wrapped with logging and
  backoff; LLM output is always schema-validated before use.

## Architecture (5 layers)

```
Layer 5  Output        FastAPI + HTMX dashboard / daily digest
Layer 4  Storage       SQLite (metadata) + ChromaDB (embeddings) on D drive
Layer 3  Intelligence  query expansion · summarisation · chains · comparison
Layer 2  Orchestrator  the agent loop: tool routing, retries, decisions
Layer 1  Ingestion     arXiv + Semantic Scholar fetchers
Cross    Config + LLM  typed settings · Gemini->Gemma provider chain
```

Your original contribution lives in **Layers 2–3** — the agentic pipeline, the
keyword-expansion algorithm, the research-chain construction, and the comparative
analysis framework. The LLM is a tool called inside your logic, not the project.

## Module status

| # | Module | Layer | Status |
|---|--------|-------|--------|
| 1 | `config` | infra | ✅ done |
| – | `llm` (Gemini + Gemma fallback) | infra | ✅ done |
| 2 | `models` | infra | ✅ done |
| 3 | `fetchers` (arXiv, Semantic Scholar) | 1 | ✅ done |
| 4 | `storage` (SQLite) + `memory` | 4 | ✅ done |
| 5 | `embeddings` (sentence-transformers) | 4 | ✅ done |
| 6 | `vector_store` (ChromaDB) | 4 | ✅ done |
| 7 | `intelligence.QueryExpander` | 3 | ✅ done |
| 8 | `intelligence.Summariser` | 3 | ✅ done |
| 9 | `intelligence.ChainBuilder` (NetworkX) | 3 | ✅ done |
| 10 | `intelligence.Comparator` (comparative analysis) | 3 | ✅ done |
| 11 | `orchestrator` (the agent loop) | 2 | ✅ done |
| – | `llm.DailyBudget` (Gemini free-tier guard) | infra | ✅ done |
| 13 | `cli` (runnable agent, OS-schedulable) | 5 | ✅ done |
| 14 | `evaluation` (summary + chain metrics) | – | ✅ done |
| 12 | `api` (read-only FastAPI dashboard) | 5 | ✅ done |
| – | report (8000 words) + portfolio | – | ⏳ Sprint 4 |
| 15 | `RelationVerdict` — typed/explained/confidence edges | 3 | ✅ Sprint 5 |
| 16 | citation grounding + co-citation/coupling | 1/3 | 🔭 Sprint 6 |
| 17 | SPECTER2/SciNCL scientific embeddings | 4 | 🔭 Sprint 6 |
| 18 | chain validation (gold lineages) + citation-intent | – | 🔭 Sprint 7 |

Phase 2 (Sprints 5–7) design: see **`EVOLUTION_CHAINS.md`**.

## 4-sprint / 8-week plan

**Sprint 1 (Wk 1–2) — Foundation & ingestion** ✅
Fetch new papers, archive them, remember what's been seen. Milestone: run the
ingestion demo twice; second run shows only new papers.

**Sprint 2 (Wk 3–4) — Intelligence core** ✅
Embeddings, vector store, query expansion, critical summariser, plus the
Gemini→Gemma fallback. Milestone: seed topic → expanded queries → fetched papers
→ structured summaries, end to end (`demos/demo_pipeline.py`).

**Sprint 3 (Wk 5–6) — Relationships & agency** *(highest-mark work)* ✅
Research-chain builder (citation direction + embedding similarity, NetworkX),
comparative-analysis framework, and the agent orchestrator that runs the full
daily loop autonomously, emitting a `DailyDigest`. Also hardened ingestion
(Semantic Scholar backoff + 1 req/sec rate limiting now the API key has arrived)
and added a proactive Gemini free-tier budget (auto-switch to Gemma before the
~12/day cap). Milestone: `demos/demo_agent.py` runs expand→fetch→summarise→chain
→compare end to end and writes a digest.

**Sprint 4 (Wk 7–8) — Interface, evaluation & writing** *(in progress)*
Done: a CLI runner (`python -m aria run`, OS-schedulable), an evaluation harness
(summary coverage/grounding + chain temporal-consistency/connectivity metrics), and a
read-only FastAPI dashboard (`uvicorn aria.api:app`) over the stored digests with a
JSON API. Remaining: polish/restyle the dashboard to taste, the human/LLM faithfulness
rating (3 evaluators, layered on the harness's `abstract_overlap`), and the final report
(8000 words) + reflective portfolio.

## Phase 2 — Chain reliability (Sprints 5–7)

Sprints 1–4 deliver a working pipeline, but the chains assert *lineage* from evidence of
*relatedness* (embedding similarity + temporal direction). Phase 2 makes the chains
**honest, evidenced, and validated** — the project's core intellectual contribution. Full
rationale, the trustworthy-edge schema, and per-sprint deliverables are in
**`EVOLUTION_CHAINS.md`**. In brief:

**Sprint 5 — Honest, explained, confidence-scored edges** ✅ *done*
Typed relations (incl. **parallel/independent**), a grounded one-line explanation, a
confidence **tier**, and **provenance** on every edge — via budget-managed LLM
verification (`ChainBuilder.verify_edges`), no new data sources. Similarity-only edges are
shown as *Candidates*, never facts. Also added the **Dataset** summary dimension. Verified
offline (106 tests) and live via Gemma.

**Sprint 6 — Citation grounding + scientific embeddings** *(substantive contribution)*
Pull Semantic Scholar references → mark edges **cited vs inferred**; add co-citation /
bibliographic-coupling signals; calibrated triangulated confidence; add **SPECTER2/SciNCL**
embeddings as a configurable, benchmarked alternative to MiniLM.

**Sprint 7 — Validation, citation-intent & expert study** *(rigour)*
A **known-lineage gold set** (e.g. AdaBoost→GBM→XGBoost→LightGBM→CatBoost) to measure edge
precision/recall by provenance tier; ROUGE-L; optional citation-intent classification; and
the proposal's 3-evaluator questionnaire tied to the confidence tiers.

*Parallel alignment track:* add the **Dataset** summary dimension (six, not five),
ROUGE-L, and dashboard **task-submission** (+ optional HTMX) to match the proposal.

## Testing strategy

Offline `pytest` suite (mocked LLM/network, toy embedder) validates logic with no
keys/GPU. Live demos validate real fetch/LLM/embeddings. Each milestone result is
logged in `DESIGN_LOG.md` as testing evidence for the report's validation section.
