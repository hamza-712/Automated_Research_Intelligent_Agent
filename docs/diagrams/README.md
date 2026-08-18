# ARIA Diagrams — Architecture & Process Flow Documentation

Modern Mermaid flowcharts and architecture diagrams for the ARIA (Agentic Research Intelligence Assistant) system.

## Rendering

All diagrams are Mermaid `.mmd` files. Render to SVG using:

```bash
# Install modern mermaid-cli (recommended):
npm install -g @mermaid-js/mermaid-cli

# Render a single diagram:
mmdc -i 01_architecture.mmd -o 01_architecture.svg

# Or batch render all:
for f in *.mmd; do mmdc -i "$f" -o "${f%.mmd}.svg"; done
```

Then open the `.svg` files in any browser or embed in markdown/docs.

---

## Diagram Index

### **01_architecture.mmd**
**5-layer system architecture + cross-cutting concerns**

The foundational view of ARIA. Shows:
- **Layer 5:** Output (FastAPI dashboard, daily digest JSON export)
- **Layer 2:** Orchestrator (agent loop: expand → fetch → chain → compare → digest)
- **Layer 3:** Intelligence (query expander, summariser, chain builder, comparator)
- **Layer 1:** Ingestion (arXiv and Semantic Scholar fetchers)
- **Layer 4:** Storage (SQLite, ChromaDB, seen-memory deduplication)
- **Cross-cutting:** Config, LLM chain (Gemini→Gemma), embeddings

**Use case:** System overview for stakeholders, architecture doc, understanding module dependencies.

---

### **02_daily_agent_flow.mmd**
**Daily orchestration workflow — end-to-end agent loop**

Walkthrough of a single day's execution:
1. Load research topics
2. Query expansion (LLM + semantic dedup, with caching)
3. Parallel fetch from arXiv + Semantic Scholar
4. Deduplication against seen-memory
5. Embedding + vector indexing
6. Summarisation (6 dimensions per paper)
7. Evolution chain construction + edge verification
8. Budget check (Gemini vs. fallback to local Gemma)
9. Comparative analysis
10. Digest generation
11. Metrics computation
12. API/dashboard update

**Use case:** Understanding the daily pipeline, identifying bottlenecks, tracking data flow.

---

### **03_chain_construction.mmd**
**Evolution chain construction — how edges are built and grounded**

Data flow from raw signals to typed, confidence-scored edges:
- **Input signals:** Embeddings (similarity), publication timestamps, citation graph, bibliographic coupling
- **Edge construction:** Filter by similarity threshold, temporal orientation (older→newer), citation awareness, build DAG
- **Verification & grounding:** LLM types edges, grounds explanations in citation context, computes confidence tiers, tags provenance
- **Output edge schema:** RelationVerdict (extends/improves/applies/parallel/contradicts), explanation, confidence, provenance list

**Use case:** Understanding chain reliability, sprint 5 design (honest edges + confidence), validation approach.

---

### **04_intelligence_pipeline.mmd**
**Intelligence module pipeline — from query to insights**

Detailed flow through the intelligence layer:
1. Research topic input
2. Query expansion (LLM rewrite + semantic expansion + redundancy filtering)
3. Paper fetching with caching
4. Deduplication (seen-memory check)
5. Embedding & indexing in ChromaDB
6. **6-dimension summarisation:**
   - Problem & context
   - Method & data
   - Results & findings
   - Limitations
   - Future work
   - Impact & dataset
7. SQLite archiving
8. Vector search & relevance ranking (top-K)
9. Evolution chain construction
10. Edge verification
11. Comparative analysis
12. Insights synthesis
13. Digest generation & export

**Use case:** Understanding paper processing, summarisation logic, similarity-based ranking.

---

### **05_llm_budget_fallback.mmd**
**LLM budget guard & Gemini→Gemma fallback logic**

Decision tree for LLM calls:
- **Budget check:** Daily quota + 5 req/min rate limit
- **Within quota:** Call Gemini (high-reasoning cloud model)
- **Over quota or rate-limited:** Switch to local Gemma (Ollama 4B on P2000 GPU)
- **Fallback error:** Graceful fail (return null/empty)
- **Schema validation:** Pydantic check before returning
- **Daily tracking:** Budget log for next-day decisions

**Rate limits shown:**
- Gemini: 5 req/min, ~12 req/day
- Gemma: unlimited (local)
- Semantic Scholar: 1 req/sec + exponential backoff

**Use case:** Understanding budget constraints, cost management, local fallback strategy.

---

### **06_deep_search_levels.mmd**
**Deep Search tiered design — cost vs. accuracy trade-off (future work)**

Four depth levels for on-demand research-chain analysis:

1. **Level 0 — Instant (BUILT):**
   - Reads: embeddings, dates, S2 refs
   - Method: similarity + temporal direction
   - Grounding: provenance tags + confidence tiers
   - Time: seconds | Cost: zero LLM

2. **Level 1 — Verify (SPRINT 5 DONE):**
   - Reads: abstracts + citation context
   - Method: LLM verifies relation type
   - Grounding: explanations reference context
   - Time: minutes | Cost: mostly Gemma

3. **Level 2 — Derive (FUTURE):**
   - Reads: structured claims (cached per paper)
   - Method: grounded derivation judgment
   - Grounding: "no quote → no edge" rule
   - Time: tens of min → hours | Cost: Gemma bulk + Gemini budget-paced

4. **Level 3 — Deep (FUTURE):**
   - Reads: full text + methods + results
   - Method: multi-pass claim extraction + reconciliation
   - Grounding: reconcile conflicts + surface uncited links
   - Time: hours → days | Cost: Gemini on ambiguous pairs

**Use case:** Future-work planning, explaining accuracy/cost ladder, Phase 2 design.

---

### **07_evaluation_pipeline.mmd**
**Validation & evaluation — gold corpus → metrics → human study**

End-to-end evaluation workflow:
1. **Ground truth:** 9 hand-verified gold lineages
2. **Run ARIA:** Produce predicted chains on same papers
3. **Baseline:** Citation-graph-only as comparison
4. **Edge evaluation:**
   - Precision by tier (High/Medium/Candidate)
   - Recall (% lineages found)
   - ROUGE-L (sequence matching)
   - F1 by confidence tier
5. **Grounding evaluation:**
   - Check explanations for citation context
   - Compute grounding coverage %
6. **Summary coverage:**
   - Recall vs. gold bullets
   - Brevity score
7. **Chain topology:**
   - Temporal consistency (older→newer)
   - Connectivity (% edges in main component)
8. **3-evaluator human study (SPRINT 7):**
   - 3 raters, 5 chains each, 5 Likert questions per chain
   - Inter-rater agreement (Cohen's κ)
9. **Final validation report → JSON/CSV export**

**Use case:** Understanding evaluation methodology, sprint 7 design, reporting metrics.

---

## Color Scheme

- **Blue:** Output/Interface (Layer 5)
- **Orange:** Orchestrator (Layer 2)
- **Purple:** Intelligence (Layer 3)
- **Green:** Ingestion (Layer 1)
- **Pink/Red:** Storage (Layer 4)
- **Gray:** Cross-cutting (Config, LLM, Embeddings)
- **Yellow:** Decision points
- **Light backgrounds:** Process/transformation nodes

---

## Integration with Docs

These diagrams are **source of truth** for:
- **Architecture justification** in the dissertation design-rationale section
- **Methodology explanation** in the evaluation chapter
- **Pipeline walkthrough** in appendices
- **Future-work contextualization** (Deep Search levels)

Update diagrams when:
- A new layer or module is added
- A process step changes
- Budget/rate limits are updated
- New evaluation metrics are computed

---

## Notes

- All diagrams are **self-contained** — no external dependencies beyond Mermaid
- **Mermaid version:** 10.6+ recommended for best rendering
- **Accessibility:** Diagrams use semantic labels (no emojis) for clarity and professional presentation
- **Rendering hints:** For large diagrams (01, 02, 03), ensure viewport is at least 1200×800 for clarity
