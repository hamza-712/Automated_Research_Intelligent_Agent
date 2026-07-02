# ARIA — Agentic Research Intelligence Assistant

Autonomous daily literature-monitoring and analysis for **G-Research's** quantitative
research division (COM777 Applied Consulting Project). ARIA fetches new papers,
expands a researcher's keywords, writes critical summaries, builds evolutionary
chains of related work, and runs comparative analysis — on a daily schedule.

- **Architecture & build plan:** `ROADMAP.md`
- **Design rationale + per-step self-analysis:** `DESIGN_LOG.md`
- **Evolution-chain reliability & Phase-2 plan:** `EVOLUTION_CHAINS.md`

## Implemented so far

**Sprint 1 — foundation & ingestion**
- `config` — typed settings from `.env` (data lives on the D drive)
- `models` — `Paper`, `PaperSummary`, `ChainNode`, `ComparisonResult`
- `fetchers` — arXiv + Semantic Scholar → one normalised `Paper`, with dedupe
- `storage` — SQLite archive + seen-papers memory (daily dedupe)

**LLM layer — Gemini → Gemma fallback**
- `llm` — `GeminiProvider` (primary) + `OllamaProvider` (your local Gemma),
  wrapped by `FallbackLLM`. When Gemini quota runs out it switches to Gemma
  automatically. Structured (Pydantic-validated) output works on both.

**Sprint 2 — intelligence core**
- `embeddings` — local sentence-transformers (runs on the P2000)
- `vector_store` — persistent ChromaDB on the D drive
- `intelligence.QueryExpander` — LLM expansion + embedding relevance/redundancy filter
- `intelligence.Summariser` — structured critical summaries, framed for G-Research

**Sprint 3 — relationships & agency**
- `intelligence.ChainBuilder` — evolutionary research chains (embedding similarity +
  time/citation direction) as a NetworkX DAG; deterministic, no LLM cost
- `intelligence.Comparator` — comparative-analysis table from the summaries, plus a
  one-call synthesis of key differences
- `orchestrator` — the autonomous daily loop: expand → fetch → archive → embed →
  find-new → rank-by-relevance → summarise → chain → compare → `DailyDigest`
- `llm.DailyBudget` — proactive Gemini free-tier guard (auto-switches to Gemma before
  the ~12/day cap; spaces calls under 5/min). Semantic Scholar now uses its API key
  with 1 req/sec rate limiting and exponential backoff.

**Sprint 4 (in progress) — interface & evaluation**
- `cli` — `python -m aria run "topic"` runs the agent (OS-schedulable via Task
  Scheduler / cron); also `recent`, `digests`, and `show`
- `evaluation` — quantitative metrics (summary coverage/grounding, chain
  temporal-consistency/connectivity) for the report's validation section
- `api` — read-only FastAPI dashboard (`uvicorn aria.api:app`) over the stored
  digests, with a matching JSON API

## Setup (Windows)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

copy .env.example .env
# edit .env: GEMINI_API_KEY, ARIA_DATA_DIR=D:/aria_data, OLLAMA_MODEL=gemma
```

For the local fallback, make sure Ollama is running and the model is pulled:

```bash
ollama pull gemma
ollama serve        # if not already running
```

## Verify

```bash
pytest                          # offline unit tests — no keys/network/GPU needed
python demos/demo_fetchers.py   # live arXiv + Semantic Scholar
python demos/demo_ingestion.py  # run TWICE -> second run shows 0 new (dedupe works)
python demos/demo_llm.py        # shows the Gemini -> Gemma chain
python demos/demo_pipeline.py   # full Sprint 2: expand -> fetch -> summarise
python demos/demo_agent.py      # full Sprint 3 agent loop -> DailyDigest
```

`demo_agent.py` defaults to **local Gemma** (zero Gemini cost); add `--gemini` to use
the cloud chain, or pass a seed topic as an argument.

## Daily use

```bash
python -m aria run "regime detection" "volatility forecasting"   # local Gemma
python -m aria run --gemini "factor models"                       # cloud chain
python -m aria recent      # recently archived papers
python -m aria digests     # saved daily digests (D:/aria_data/digests)
```

Schedule it by pointing Windows Task Scheduler (or cron) at `python -m aria run
"<your topics>"` once a day; `--every HOURS` is available for a simple in-process loop.

## Dashboard

```bash
uvicorn aria.api:app          # http://127.0.0.1:8000  (read-only)
```

Lists every saved digest and renders each one (summaries, evolution chain, key
differences) with its evaluation metrics. A JSON API mirrors it at `/api/digests` and
`/api/digest/{name}`.

`pytest` is fully offline (LLM and network are mocked; model/Chroma tests auto-skip
if those packages aren't installed yet). The demos need internet and an LLM.

## Layout

```
aria/
  config.py            settings
  models.py            Pydantic schemas (the system's spine) + DailyDigest
  embeddings.py        local embeddings + cosine helper
  vector_store.py      ChromaDB wrapper
  orchestrator.py      the daily agent loop -> DailyDigest
  cli.py               `python -m aria` entry point
  api.py               read-only FastAPI dashboard
  evaluation.py        summary + chain quality metrics
  llm/                 provider abstraction + Gemini/Gemma fallback + budget guard
  fetchers/            arXiv + Semantic Scholar (backoff + rate limiting)
  storage/             SQLite + seen-papers memory
  intelligence/        query expansion · summariser · chain builder · comparator
demos/                 standalone runnable end-to-end scripts
tests/                 offline pytest suite + test doubles
```

## Next

Sprint 4 (remaining) — a FastAPI/HTMX dashboard over the stored digests, the
human/LLM faithfulness rating layered on the evaluation harness, and the final
report. The CLI runner and the evaluation harness are already in place. See
`ROADMAP.md`.
