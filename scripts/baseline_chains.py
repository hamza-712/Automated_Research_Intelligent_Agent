"""Phase 2 tooling — baseline chain reconstruction on the known-lineage corpus.

Loads the cached corpus (`build_corpus.py` first), runs the *current* structural chain
builder (similarity + temporal direction only — no LLM, no citations), and scores it
against the gold lineages. This is the "before" snapshot: after Sprint 6 (citations +
scientific embeddings) we re-run this and compare.

Two views isolate the two error sources:
  * per-lineage  — feed one lineage at a time: tests ordering *within* a known line.
  * combined     — feed all lineages at once: tests cross-lineage contamination.

Run:  HF_HOME=D:/hf_cache ./venv/Scripts/python.exe scripts/baseline_chains.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aria.config import settings                       # noqa: E402
from aria.embeddings import Embedder                   # noqa: E402
from aria.evaluation import evaluate_chain, evaluate_chain_vs_gold  # noqa: E402
from aria.intelligence.chain_builder import ChainBuilder  # noqa: E402
from aria.models import Paper                          # noqa: E402

CORPUS = settings.data_dir / "corpus"
GOLD = REPO / "corpus" / "gold_lineages.json"
MIN_SIM = 0.35


def _load():
    records = json.loads((CORPUS / "papers.json").read_text(encoding="utf-8"))
    papers = {r["key"]: Paper(**r["paper"]) for r in records}
    lineage_of_key = {r["key"]: r["lineage"] for r in records}
    return papers, lineage_of_key


def _gold_maps(papers, lineage_of_key):
    """Build gold_parent (uid->parent_uid) and lineage_of (uid->lineage) over resolved keys."""
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    gold_parent, lineage_of, by_lineage = {}, {}, {}
    for lin in gold["lineages"]:
        prev_uid = None
        keys = []
        for spec in lin["papers"]:
            key = spec["key"]
            if key not in papers:            # unresolved — skip, link to previous resolved
                continue
            uid = papers[key].uid
            gold_parent[uid] = prev_uid
            lineage_of[uid] = lin["id"]
            prev_uid = uid
            keys.append(key)
        by_lineage[lin["id"]] = keys
    return gold_parent, lineage_of, by_lineage


def _fmt_gold(ev) -> str:
    return (f"parent_acc={ev.parent_accuracy:.2f}  lineage_acc={ev.lineage_accuracy:.2f}  "
            f"edge_P={ev.edge_precision:.2f} R={ev.edge_recall:.2f} F1={ev.edge_f1:.2f}  "
            f"root_acc={ev.root_accuracy:.2f}  (n={ev.n_scored})")


def main() -> int:
    if not (CORPUS / "papers.json").exists():
        print("No cached corpus. Run scripts/build_corpus.py first.")
        return 1

    papers, lineage_of_key = _load()
    gold_parent, lineage_of, by_lineage = _gold_maps(papers, lineage_of_key)
    builder = ChainBuilder(embedder=Embedder(), min_similarity=MIN_SIM)

    out = [f"# Baseline chain reconstruction (before Sprint 6)\n",
           f"Embedder: `{settings.embedding_model}`  ·  min_similarity={MIN_SIM}  ·  "
           f"structural only (no LLM, no citations)\n",
           f"Papers resolved: {len(papers)}\n"]

    # ---- per-lineage -------------------------------------------------- #
    out.append("## Per-lineage (ordering within a known line)\n")
    for lin_id, keys in by_lineage.items():
        if len(keys) < 2:
            continue
        subset = [papers[k] for k in keys]
        g = builder.build(subset)
        chain = builder.to_chain_nodes(g)
        ev = evaluate_chain_vs_gold(chain, gold_parent, lineage_of)
        print(f"[{lin_id}] {_fmt_gold(ev)}")
        out.append(f"### {lin_id}\n```\n{builder.render_text(g)}\n```\n")
        out.append(f"- {_fmt_gold(ev)}\n")

    # ---- combined ----------------------------------------------------- #
    all_papers = list(papers.values())
    g = builder.build(all_papers)
    chain = builder.to_chain_nodes(g)
    ev = evaluate_chain_vs_gold(chain, gold_parent, lineage_of)
    ce = evaluate_chain(chain)
    print(f"[combined] {_fmt_gold(ev)}")
    out.append("## Combined (all lineages together — cross-lineage contamination)\n")
    out.append(f"```\n{builder.render_text(g)}\n```\n")
    out.append(f"- gold: {_fmt_gold(ev)}\n")
    out.append(f"- structural: {json.dumps(asdict(ce))}\n")

    report = CORPUS / "baseline_report.md"
    report.write_text("\n".join(out), encoding="utf-8")
    print(f"\nWrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
