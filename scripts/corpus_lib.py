"""Shared loaders for the known-lineage corpus (used by baseline_chains.py + calibrate.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aria.config import settings                       # noqa: E402
from aria.intelligence.chain_builder import (          # noqa: E402
    build_citation_index, build_coupling_index,
)
from aria.models import Paper, Reference               # noqa: E402

CORPUS = settings.data_dir / "corpus"
GOLD = REPO / "corpus" / "gold_lineages.json"


def load_papers():
    records = json.loads((CORPUS / "papers.json").read_text(encoding="utf-8"))
    return {r["key"]: Paper(**r["paper"]) for r in records}


def load_references():
    path = CORPUS / "references.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        uid: [Reference(
            cited_paper_id=r.get("cited_paper_id"), cited_arxiv=r.get("cited_arxiv"),
            cited_doi=r.get("cited_doi"), cited_title=r.get("cited_title", ""),
            intents=tuple(r.get("intents") or ()), is_influential=bool(r.get("is_influential")),
            contexts=tuple(r.get("contexts") or ()),
        ) for r in refs]
        for uid, refs in raw.items()
    }


def gold_maps(papers):
    """gold_parent (uid->parent_uid) + lineage_of (uid->lineage) + ordered keys per lineage.

    Honours an explicit `parent` key on a paper spec (sibling/non-linear lineages); otherwise
    the parent is the previous *resolved* paper in the list."""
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


def citation_and_coupling(papers, references):
    return (build_citation_index(list(papers.values()), references),
            build_coupling_index(references))
