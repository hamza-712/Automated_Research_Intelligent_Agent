"""Phase 2 tooling — chain reconstruction on the known-lineage corpus (before/after).

Runs the chain builder against the gold lineages in two modes and prints the delta:

  * structural  — similarity + temporal only (the Sprint 5 "before").
  * cited        — citation-aware parent selection + bibliographic coupling (Sprint 6).

Per-lineage isolates ordering *within* a line; combined tests cross-lineage contamination.
Pass `--embedder MODEL` to benchmark a different embedder (e.g. allenai/specter) against
the default MiniLM.

Run:  HF_HOME=D:/hf_cache ./venv/Scripts/python.exe scripts/baseline_chains.py
      HF_HOME=D:/hf_cache ./venv/Scripts/python.exe scripts/baseline_chains.py --embedder allenai/specter
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aria.config import settings                       # noqa: E402
from aria.embeddings import Embedder                   # noqa: E402
from aria.evaluation import evaluate_chain_vs_gold     # noqa: E402
from aria.intelligence.chain_builder import (          # noqa: E402
    ChainBuilder, build_citation_index, build_coupling_index,
)
from aria.models import Paper, Reference               # noqa: E402

CORPUS = settings.data_dir / "corpus"
GOLD = REPO / "corpus" / "gold_lineages.json"
MIN_SIM = 0.35


def _load_papers():
    records = json.loads((CORPUS / "papers.json").read_text(encoding="utf-8"))
    return {r["key"]: Paper(**r["paper"]) for r in records}


def _load_references():
    path = CORPUS / "references.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for uid, refs in raw.items():
        out[uid] = [Reference(
            cited_paper_id=r.get("cited_paper_id"), cited_arxiv=r.get("cited_arxiv"),
            cited_doi=r.get("cited_doi"), cited_title=r.get("cited_title", ""),
            intents=tuple(r.get("intents") or ()), is_influential=bool(r.get("is_influential")),
            contexts=tuple(r.get("contexts") or ()),
        ) for r in refs]
    return out


def _gold_maps(papers):
    """gold_parent (uid->parent_uid) + lineage_of (uid->lineage) + ordered keys per lineage.

    Honours an explicit `parent` key on a paper spec (for sibling/non-linear lineages);
    otherwise the parent is the previous *resolved* paper in the list.
    """
    gold = json.loads(GOLD.read_text(encoding="utf-8"))
    gold_parent, lineage_of, by_lineage = {}, {}, {}
    for lin in gold["lineages"]:
        prev_uid, keys = None, []
        for spec in lin["papers"]:
            key = spec["key"]
            if key not in papers:
                continue
            uid = papers[key].uid
            if spec.get("parent"):
                gold_parent[uid] = papers[spec["parent"]].uid if spec["parent"] in papers else None
            else:
                gold_parent[uid] = prev_uid
            lineage_of[uid] = lin["id"]
            prev_uid = uid
            keys.append(key)
        by_lineage[lin["id"]] = keys
    return gold_parent, lineage_of, by_lineage


def _fmt(ev) -> str:
    return (f"parent={ev.parent_accuracy:.2f} lineage={ev.lineage_accuracy:.2f} "
            f"edgeF1={ev.edge_f1:.2f} root={ev.root_accuracy:.2f} (n={ev.n_scored})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=settings.embedding_model)
    args = ap.parse_args()

    if not (CORPUS / "papers.json").exists():
        print("No cached corpus. Run scripts/build_corpus.py first.")
        return 1

    papers = _load_papers()
    references = _load_references()
    gold_parent, lineage_of, by_lineage = _gold_maps(papers)
    builder = ChainBuilder(embedder=Embedder(model_name=args.embedder), min_similarity=MIN_SIM)

    citations = build_citation_index(list(papers.values()), references)
    coupling = build_coupling_index(references)
    n_cited_edges = sum(len(v) for v in citations.values())

    out = [f"# Chain reconstruction: before vs after (Sprint 6)\n",
           f"Embedder: `{args.embedder}`  ·  min_similarity={MIN_SIM}\n",
           f"Papers: {len(papers)}  ·  papers-with-refs: {len(references)}  ·  "
           f"intra-set citation edges: {n_cited_edges}\n"]

    def run(subset, mode):
        cites = citations if mode == "cited" else None
        coup = coupling if mode == "cited" else None
        g = builder.build(subset, citations=cites, coupling=coup)
        chain = builder.to_chain_nodes(g)
        return g, evaluate_chain_vs_gold(chain, gold_parent, lineage_of)

    print(f"embedder: {args.embedder}\n")
    print(f"{'lineage':<26} {'structural (before)':<42} {'cited (after)'}")
    out.append("## Per-lineage: structural (before) vs cited (after)\n")
    for lin_id, keys in by_lineage.items():
        if len(keys) < 2:
            continue
        subset = [papers[k] for k in keys]
        _, before = run(subset, "structural")
        g_after, after = run(subset, "cited")
        print(f"{lin_id:<26} {_fmt(before):<42} {_fmt(after)}")
        out.append(f"### {lin_id}\nbefore: {_fmt(before)}\nafter:  {_fmt(after)}\n")
        out.append(f"```\n{builder.render_text(g_after)}\n```\n")

    allp = list(papers.values())
    _, cb = run(allp, "structural")
    g_after, ca = run(allp, "cited")
    print(f"\n{'COMBINED':<26} {_fmt(cb):<42} {_fmt(ca)}")
    out.append("## Combined (all lineages)\n")
    out.append(f"before: {_fmt(cb)}\nafter:  {_fmt(ca)}\n")
    out.append(f"```\n{builder.render_text(g_after)}\n```\n")

    tag = args.embedder.split("/")[-1]
    report = CORPUS / f"chains_{tag}.md"
    report.write_text("\n".join(out), encoding="utf-8")
    print(f"\nWrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
