"""Module 12 — read-only dashboard (FastAPI).

A small, clean web view over the `DailyDigest` JSON files the agent writes to
`D:/aria_data/digests`. Two pages — an index of runs and a per-digest detail
(summaries, the evolution chain, the comparison, and evaluation metrics) — plus a
matching JSON API.

Deliberately minimal and read-only: it serves what the agent already produced, so it
never calls an LLM or the network, adds no template/JS dependency, and is fully
testable offline via FastAPI's `TestClient` (`create_app()` takes the digest dir).

    uvicorn aria.api:app --reload      # http://127.0.0.1:8000
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .config import settings
from .evaluation import evaluate_digest
from .models import ComparisonResult, DailyDigest


def create_app(digest_dir: Optional[Path] = None) -> FastAPI:
    app = FastAPI(title="ARIA dashboard", docs_url="/docs")
    digests_path = digest_dir or (settings.data_dir / "digests")

    def _files() -> List[Path]:
        return sorted(digests_path.glob("*.json"), reverse=True) if digests_path.exists() else []

    def _safe_path(name: str) -> Path:
        # Only allow a bare *.json filename inside the digests directory (no traversal).
        if name != Path(name).name or not name.endswith(".json"):
            raise HTTPException(status_code=400, detail="invalid digest name")
        path = digests_path / name
        if not path.exists():
            raise HTTPException(status_code=404, detail="digest not found")
        return path

    def _load(path: Path) -> DailyDigest:
        return DailyDigest.model_validate_json(path.read_text(encoding="utf-8"))

    def _list() -> List[tuple]:
        items = []
        for f in _files():
            try:
                items.append((f.name, _load(f)))
            except Exception:  # noqa: BLE001 - skip a corrupt file, show the rest
                continue
        return items

    # ---- HTML views --------------------------------------------------- #
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        items = _list()
        if not items:
            body = ("<h1>Daily digests</h1><p class='empty'>No digests yet. Run "
                    "<code>python -m aria run \"your topic\"</code>.</p>")
            return _layout("ARIA", body)

        rows = "".join(
            f"<li><a href='/digest/{html.escape(name)}'>{html.escape(d.seed)}</a>"
            f"<span class='meta'>{d.generated_at:%Y-%m-%d %H:%M}"
            f"<span class='badge'>{d.new_count} new</span>"
            f"<span class='badge'>{len(d.summaries)} summarised</span></span></li>"
            for name, d in items
        )
        body = (f"<h1>Daily digests</h1><p class='muted'>{len(items)} run"
                f"{'s' if len(items) != 1 else ''} on file.</p>"
                f"<ul class='list'>{rows}</ul>")
        return _layout("ARIA", body)

    @app.get("/digest/{name}", response_class=HTMLResponse)
    def digest_view(name: str) -> str:
        digest = _load(_safe_path(name))
        return _layout(f"ARIA — {digest.seed}", _detail_body(digest))

    # ---- JSON API ----------------------------------------------------- #
    @app.get("/api/digests")
    def api_digests() -> list:
        return [
            {"name": name, "seed": d.seed, "generated_at": d.generated_at.isoformat(),
             "new": d.new_count, "summarised": len(d.summaries)}
            for name, d in _list()
        ]

    @app.get("/api/digest/{name}")
    def api_digest(name: str) -> dict:
        digest = _load(_safe_path(name))
        return {"digest": digest.model_dump(mode="json"), "metrics": evaluate_digest(digest)}

    return app


# --------------------------------------------------------------------------- #
# Rendering helpers (pure functions — easy to read and unit-test).
# --------------------------------------------------------------------------- #
def _detail_body(digest: DailyDigest) -> str:
    metrics = evaluate_digest(digest)
    parts = [
        "<p><a href='/'>&larr; all digests</a></p>",
        f"<h1>{html.escape(digest.seed)}</h1>",
        f"<p class='muted'>{digest.generated_at:%Y-%m-%d %H:%M}</p>",
        _chips(digest, metrics),
    ]

    if digest.expanded_queries:
        qs = ", ".join(html.escape(q) for q in digest.expanded_queries)
        parts.append(f"<p class='muted'><b>Expanded queries:</b> {qs}</p>")

    if digest.summaries:
        parts.append("<h2>New papers</h2>")
        for p in digest.new_papers:
            summary = digest.summaries.get(p.uid)
            if summary:
                parts.append(_summary_card(p, summary))

    if digest.chain:
        parts.append("<h2>Research evolution chain</h2>")
        parts.append(
            "<p class='muted' style='font-size:.83rem'>Each edge shows a relation type, a "
            "confidence <b>tier</b>, and its <b>provenance</b>. <em>Similarity-only</em> "
            "links are at most <b>Candidate</b> — relatedness inferred from embeddings + "
            "date, not verified lineage; LLM-verified edges carry an explanation.</p>")
        parts.append(_chain_tree(digest.chain))

    if digest.comparison and digest.comparison.key_differences:
        titles = {p.uid: p.title for p in digest.new_papers}
        parts.append("<h2>Comparison</h2>")
        parts.append(_comparison(digest.comparison, titles))

    if digest.notes:
        notes = "".join(f"<li>{html.escape(n)}</li>" for n in digest.notes)
        parts.append(f"<h2>Notes</h2><ul class='diffs'>{notes}</ul>")

    return "\n".join(parts)


def _chips(digest: DailyDigest, metrics: dict) -> str:
    s, c = metrics["summary"], metrics["chain"]
    chips = [
        ("Fetched", digest.fetched_count),
        ("New", digest.new_count),
        ("Summarised", len(digest.summaries)),
        ("Coverage", _pct(s["dimension_coverage"])),
        ("Grounding", _pct(s["abstract_overlap"])),
        ("Chain edges", c["n_edges"]),
        ("Chain time-consistency", _pct(c["temporal_consistency"])),
        ("Longest line", c["longest_line"]),
    ]
    return "<div class='chips'>" + "".join(
        f"<span class='chip'><b>{html.escape(str(v))}</b> {html.escape(label)}</span>"
        for label, v in chips
    ) + "</div>"


def _summary_card(paper, summary) -> str:
    fields = [
        ("Problem", summary.problem),
        ("Method", summary.method),
        ("Dataset", summary.dataset or "—"),
        ("Results", summary.results),
        ("Limitations", summary.limitations),
        ("Relevance", summary.relevance_to_client or "—"),
    ]
    rows = "".join(
        f"<div class='field'><span class='k'>{k}</span>{html.escape(v or '—')}</div>"
        for k, v in fields
    )
    year = paper.year or "?"
    link = (f"<a href='{html.escape(paper.url)}' target='_blank' rel='noopener'>↗</a>"
            if paper.url else "")
    return (f"<div class='card'><h3>{html.escape(paper.title)} "
            f"<span class='muted'>({year})</span> {link}</h3>{rows}</div>")


def _chain_tree(chain) -> str:
    children: dict = {}
    for node in chain:
        children.setdefault(node.parent_uid, []).append(node)

    def render(node) -> str:
        meta = ""
        if node.parent_uid:
            rel = html.escape(str(node.relation_to_parent or "related"))
            tier = node.confidence_tier or "?"
            prov = "+".join(node.provenance) if node.provenance else "similarity"
            # Direction basis: an arrow drawn from a real citation is evidenced; one drawn
            # only from publication order is inferred (weaker) — surface the difference.
            arrow = "cited↦" if node.direction_basis == "citation" else "inferred↦"
            meta = (
                f"<span class='rel tier-{html.escape(tier.lower())}'>{rel}</span>"
                f"<span class='badge'>{html.escape(tier)}</span>"
                f"<span class='badge'>{html.escape(arrow)}</span>"
                f"<span class='badge'>{html.escape(prov)}</span>"
                f"<span class='badge'>sim {node.similarity}</span>"
            )
        expl = (f"<div class='expl'>{html.escape(node.explanation)}</div>"
                if node.explanation else "")
        kids = children.get(node.paper_uid, [])
        inner = "".join(render(k) for k in kids)
        sub = f"<ul>{inner}</ul>" if inner else ""
        year = node.year or "?"
        return (f"<li>{html.escape(node.title)} <span class='muted'>({year})</span> "
                f"{meta}{expl}{sub}</li>")

    roots = children.get(None, [])
    return "<ul class='tree'>" + "".join(render(r) for r in roots) + "</ul>"


def _comparison(comp: ComparisonResult, titles: dict) -> str:
    cols = comp.paper_uids
    head = "".join(f"<th>P{i + 1}</th>" for i in range(len(cols)))
    body_rows = ""
    for dim in comp.dimensions:
        cells = "".join(
            f"<td>{html.escape(comp.rows.get(uid, {}).get(dim, '—'))}</td>" for uid in cols
        )
        body_rows += f"<tr><th>{html.escape(dim)}</th>{cells}</tr>"
    legend = "".join(
        f"<li><b>P{i + 1}</b>: {html.escape(titles.get(uid, uid))}</li>"
        for i, uid in enumerate(cols)
    )
    diffs = ""
    if comp.key_differences:
        items = "".join(f"<li>{html.escape(d)}</li>" for d in comp.key_differences)
        diffs = f"<h3>Key differences</h3><ul class='diffs'>{items}</ul>"
    return (f"<table class='cmp'><tr><th>Dimension</th>{head}</tr>{body_rows}</table>"
            f"<ul class='diffs'>{legend}</ul>{diffs}")


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _layout(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(title)}</title><style>{_CSS}</style></head><body>"
        "<header class='top'><div class='wrap'>"
        "<a class='brand' href='/'>ARIA<span>.</span></a>"
        "<span class='sub'>research digest dashboard</span></div></header>"
        f"<main class='wrap'>{body}</main></body></html>"
    )


_CSS = """
:root{--fg:#1a1d21;--muted:#6b7280;--line:#e6e8eb;--accent:#0b5fff;--chip:#f4f6f8}
*{box-sizing:border-box}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
color:var(--fg);background:#fff;margin:0;line-height:1.55}
.wrap{max-width:54rem;margin:0 auto;padding:0 1.25rem}
main.wrap{padding-top:1.5rem;padding-bottom:4rem}
header.top{border-bottom:1px solid var(--line)}
header.top .wrap{display:flex;align-items:baseline;gap:.6rem;padding-top:1rem;padding-bottom:1rem}
.brand{font-weight:700;letter-spacing:-.02em;font-size:1.15rem;color:var(--fg)}
.brand span{color:var(--accent)}
.sub{color:var(--muted);font-size:.85rem}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
h1{font-size:1.55rem;letter-spacing:-.02em;margin:.2rem 0 .15rem}
h2{font-size:1.05rem;margin:2rem 0 .6rem;letter-spacing:-.01em}
h3{font-size:.97rem;margin:0 0 .4rem}
.muted{color:var(--muted)}
.empty{color:var(--muted);padding:2rem 0}
code{background:var(--chip);padding:.1rem .35rem;border-radius:5px;font-size:.85em}
.chips{display:flex;flex-wrap:wrap;gap:.45rem;margin:1rem 0 .5rem}
.chip{background:var(--chip);border:1px solid var(--line);border-radius:999px;
padding:.22rem .7rem;font-size:.8rem;color:var(--muted)}
.chip b{color:var(--fg);font-weight:600}
ul.list{list-style:none;padding:0;margin:1rem 0}
ul.list li{border-bottom:1px solid var(--line);padding:.75rem 0;display:flex;
justify-content:space-between;align-items:baseline;gap:1rem}
ul.list li:last-child{border-bottom:0}
ul.list .meta{color:var(--muted);font-size:.85rem;display:flex;align-items:center;gap:.4rem;white-space:nowrap}
.badge{font-size:.72rem;color:var(--muted);background:var(--chip);
border:1px solid var(--line);border-radius:6px;padding:.05rem .4rem;margin-left:.35rem}
.card{border:1px solid var(--line);border-radius:10px;padding:1rem 1.1rem;margin:.8rem 0}
.card .field{margin:.35rem 0;font-size:.92rem}
.card .field .k{color:var(--muted);font-weight:600;margin-right:.4rem}
ul.tree,ul.tree ul{list-style:none;margin:0;padding-left:1.1rem}
ul.tree ul{border-left:1px solid var(--line)}
ul.tree li{padding:.25rem 0;font-size:.92rem}
.rel{font-size:.72rem;font-weight:600;padding:.05rem .45rem;border-radius:6px;margin-left:.35rem}
.tier-high{background:#e7f6ec;color:#1a7f37;border:1px solid #b7e0c2}
.tier-medium{background:#e8f0fe;color:#1a56db;border:1px solid #c3d5f7}
.tier-candidate{background:#fef7e6;color:#9a6700;border:1px solid #f2e0b0}
.tier-weak{background:#f4f6f8;color:#6b7280;border:1px solid #e6e8eb}
.expl{font-size:.83rem;color:#444;margin:.15rem 0 .1rem}
table.cmp{border-collapse:collapse;width:100%;font-size:.84rem;margin:.5rem 0}
table.cmp th,table.cmp td{border:1px solid var(--line);padding:.4rem .55rem;
vertical-align:top;text-align:left}
table.cmp th{background:var(--chip);font-weight:600}
ul.diffs{padding-left:1.1rem;margin:.4rem 0}
ul.diffs li{margin:.2rem 0;font-size:.9rem}
"""


# Module-level app for `uvicorn aria.api:app` (uses the default digests directory).
app = create_app()
