"""Sprint 7 tooling — calibrate the chain builder against the gold corpus.

Two calibrations, both data-driven (no hand-tuned magic numbers):

  1. **Similarity threshold sweep** (per embedder). SPECTER's similarities sit higher than
     MiniLM's, so a single 0.35 floor over-connects it (Sprint 6 finding). Sweep the floor on
     the combined corpus and report the value that maximises edge-F1 while keeping founders
     un-parented (root-accuracy) — the recommended per-embedder default.
  2. **Tier reliability.** With citations on, group the drawn edges by confidence tier and
     report precision per tier — the check that High actually beats Medium beats Candidate.

Run:  HF_HOME=D:/hf_cache ./venv/Scripts/python.exe scripts/calibrate.py
      HF_HOME=D:/hf_cache ./venv/Scripts/python.exe scripts/calibrate.py --embedder allenai/specter
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from corpus_lib import (                               # noqa: E402  (also sets sys.path)
    CORPUS, citation_and_coupling, gold_maps, load_papers, load_references,
)

from aria.config import settings                       # noqa: E402
from aria.embeddings import Embedder                   # noqa: E402
from aria.evaluation import evaluate_chain_vs_gold, evaluate_tier_reliability  # noqa: E402
from aria.intelligence.chain_builder import ChainBuilder  # noqa: E402

THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
TIER_ORDER = ["High", "Medium", "Candidate", "Weak"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default=settings.embedding_model)
    args = ap.parse_args()

    papers = load_papers()
    references = load_references()
    gold_parent, lineage_of, _ = gold_maps(papers)
    citations, coupling = citation_and_coupling(papers, references)
    allp = list(papers.values())
    builder = ChainBuilder(embedder=Embedder(model_name=args.embedder))

    out = [f"# Calibration — `{args.embedder}`\n",
           f"Corpus: {len(papers)} papers, {sum(len(v) for v in citations.values())} "
           f"intra-set citations\n"]

    # 1) threshold sweep (structural, so it isolates the embedding geometry) ---- #
    print(f"embedder: {args.embedder}\n\n== threshold sweep (structural) ==")
    print(f"{'thr':>5} {'parent':>7} {'lineage':>8} {'root':>6} {'edgeF1':>7} {'composite':>10}")
    out.append("## Threshold sweep (structural: similarity + temporal only)\n")
    out.append("| thr | parent | lineage | root | edgeF1 | composite |")
    out.append("|----|----|----|----|----|----|")
    # Recommend by edge-F1 (which already balances false vs missed edges), breaking ties
    # toward higher root-accuracy and then the *lower* threshold — the lower tie stays away
    # from the over-fragmentation cliff where everything becomes a singleton root.
    rows = []
    for thr in THRESHOLDS:
        g = builder.build(allp, min_similarity=thr)
        ev = evaluate_chain_vs_gold(builder.to_chain_nodes(g), gold_parent, lineage_of)
        composite = round((ev.edge_f1 + ev.root_accuracy) / 2, 3)
        rows.append((thr, ev))
        print(f"{thr:>5.2f} {ev.parent_accuracy:>7.2f} {ev.lineage_accuracy:>8.2f} "
              f"{ev.root_accuracy:>6.2f} {ev.edge_f1:>7.2f} {composite:>10.3f}")
        out.append(f"| {thr:.2f} | {ev.parent_accuracy:.2f} | {ev.lineage_accuracy:.2f} | "
                   f"{ev.root_accuracy:.2f} | {ev.edge_f1:.2f} | {composite:.3f} |")
    thr_best, ev_best = max(rows, key=lambda r: (round(r[1].edge_f1, 3),
                                                 round(r[1].root_accuracy, 3), -r[0]))
    print(f"\nrecommended threshold: {thr_best:.2f} "
          f"(edgeF1 {ev_best.edge_f1:.2f}, root {ev_best.root_accuracy:.2f})")
    out.append(f"\n**Recommended threshold: {thr_best:.2f}** "
               f"(max edge-F1 {ev_best.edge_f1:.2f}, root-accuracy {ev_best.root_accuracy:.2f})\n")
    best = (thr_best,)

    # 2) tier reliability (with citations, at the recommended threshold) -------- #
    g = builder.build(allp, min_similarity=best[0], citations=citations, coupling=coupling)
    rel = evaluate_tier_reliability(builder.to_chain_nodes(g), gold_parent)
    print("\n== tier reliability (cited, thr=%.2f) ==" % best[0])
    out.append("## Tier reliability (citation-grounded, at recommended threshold)\n")
    out.append("| tier | n | correct | precision |")
    out.append("|----|----|----|----|")
    for tier in TIER_ORDER:
        if tier in rel:
            r = rel[tier]
            print(f"  {tier:<10} n={r['n']:>2} precision={r['precision']:.2f}")
            out.append(f"| {tier} | {r['n']} | {r['correct']} | {r['precision']:.2f} |")

    tag = args.embedder.split("/")[-1]
    report = CORPUS / f"calibration_{tag}.md"
    report.write_text("\n".join(out), encoding="utf-8")
    print(f"\nWrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
