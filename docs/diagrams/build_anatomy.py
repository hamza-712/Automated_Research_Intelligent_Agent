"""Builder for the 'Anatomy of ARIA' hero figure (docs/diagrams/anatomy_of_aria.drawio).

Why a builder: the .drawio embeds every logo as inline base64 (~150 KB), so hand-editing
the XML is error-prone. Every cell is a named coordinate; logos embed from logos_color/;
regenerate deterministically then render-check with render_check.js.

    ./venv/Scripts/python.exe docs/diagrams/build_anatomy.py

HONEST STRUCTURE (matches aria/orchestrator.py — see the architecture review):
- The **orchestrator is the hub**. run_daily() invokes each stage in a fixed order
  (① expand → ② fetch → ③ ingest[dedupe+embed+archive] → ④ summarise → ⑤ build chains →
  ⑥ compare → ⑦ digest). Control radiates FROM the orchestrator; stages do not call each
  other. This is an *agentic orchestrated pipeline*, not a multi-agent system.
- The **LLM is a shared, budget-gated service** (Gemini 2.5 Flash API → local Gemma via
  Ollama). Stages marked ✦ (expand, summarise, chain-verify, compare) call it; the budget
  guard in GeminiProvider fails over to Gemma before the free-tier quota (llm/budget.py).
- **Caches have real readers/writers**: ③ reads seen-memory (dedupe) and writes SQLite +
  Chroma; ④ reads/writes the summary cache; ⑤ reads the embedding vectors. Gold ⚡ = cache.
- **Resilience**: every stage is wrapped; failures append to digest.notes; a partial digest
  still emits. **Evaluation** is an OFFLINE harness (aria/evaluation.py) over gold lineages.
- Client agenda enters as the seed topic; relevance feedback is drawn as future work.
"""
from __future__ import annotations

import base64
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
LOGO_DIR = HERE / "logos_color"
IMG_STYLE = ("shape=image;html=1;imageAspect=1;aspect=fixed;verticalAlign=top;"
             "image=data:image/svg+xml,{b64}")


def _embed(filename: str, recolor: str | None = None) -> str:
    svg = (LOGO_DIR / filename).read_bytes()
    if recolor is not None:  # resolve `currentColor` (wordmark letters) to a brand colour
        svg = (LOGO_DIR / filename).read_text("utf-8").replace(
            "<svg ", f'<svg style="color:{recolor}" ', 1).encode("utf-8")
    return base64.b64encode(svg).decode("ascii")


CELLS: list[str] = []


def node(cid, value, style, x, y, w, h):
    CELLS.append(
        f'                <mxCell id="{cid}" value="{value}" style="{style}" parent="1" vertex="1">\n'
        f'                    <mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/>\n'
        f'                </mxCell>')


def logo(cid, payload, x, y, w, h):
    node(cid, "", IMG_STYLE.format(b64=payload), x, y, w, h)


def edge(eid, src, tgt, style, value="", points=None, label_offset=None):
    val = f'value="{value}" ' if value else ""
    head = (f'                <mxCell id="{eid}" {val}style="{style}" parent="1" '
            f'source="{src}" target="{tgt}" edge="1">')
    off = (f'\n                        <mxPoint x="{label_offset[0]}" y="{label_offset[1]}" as="offset"/>'
           if label_offset else "")
    if points:
        pts = "".join(f'\n                            <mxPoint x="{px}" y="{py}"/>' for px, py in points)
        geo = ('\n                    <mxGeometry x="0" y="0" relative="1" as="geometry">'
               f'\n                        <Array as="points">{pts}\n                        </Array>{off}'
               '\n                    </mxGeometry>')
    elif label_offset:
        geo = ('\n                    <mxGeometry x="0" y="0" relative="1" as="geometry">'
               f'{off}\n                    </mxGeometry>')
    else:
        geo = '\n                    <mxGeometry relative="1" as="geometry"/>'
    CELLS.append(head + geo + '\n                </mxCell>')


def bolt(px, text):  # enlarged ⚡ cache glyph via inline HTML span
    return f'&lt;span style=&quot;font-size:{px}px&quot;&gt;⚡&lt;/span&gt; {text}'


def star(text):      # green ✦ marker = stage calls the shared LLM
    return f'&lt;font color=&quot;#2e7d32&quot;&gt;✦&lt;/font&gt; {text}'


# ---- styles ------------------------------------------------------------------
PLANE = ("rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};dashed=1;"
         "dashPattern=8 6;verticalAlign=top;fontStyle=1;fontSize=13;arcSize=6;")
INPUT = "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#6c8ebf;fontSize=11;"
TRIG = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;strokeColor=#999999;fontSize=10;"
        "fontColor=#333333;")
CYL = ("shape=cylinder3;whiteSpace=wrap;html=1;boundedLbl=1;backgroundOutline=1;fillColor=#f8cecc;"
       "strokeColor=#b85450;fontSize=11;verticalAlign=bottom;spacingBottom=4;")
CACHE_TAG = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#ffe082;strokeColor=#c8a415;fontSize=9;"
             "fontStyle=1;fontColor=#5c4600;arcSize=40;")
CACHE_BOX = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#fff2cc;strokeColor=#d6b656;fontSize=11;"
             "fontStyle=1;fontColor=#5c4600;arcSize=12;")
OUTPUT_BOX = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#eeeeee;strokeColor=#999999;fontSize=11;"
              "fontColor=#333333;arcSize=12;")
HUB = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#ffe0a3;strokeColor=#d79b00;fontStyle=1;"
       "fontSize=13;strokeWidth=2;arcSize=8;")
LLM_S = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=10;"
         "verticalAlign=bottom;spacingBottom=4;")
BUDGET = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#ffe6cc;strokeColor=#d79b00;fontSize=9;"
          "fontColor=#663d00;arcSize=30;")
RING = "rounded=1;whiteSpace=wrap;html=1;fillColor=#dae8fc;strokeColor=#6c8ebf;fontSize=11;"
ENV = "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={stroke};fontSize=11;"
NOTE = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#f8f8f8;strokeColor=#bbbbbb;fontSize=10;"
        "fontColor=#555555;align=left;spacingLeft=6;dashed=1;dashPattern=3 3;")
EVAL = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#f0e8ff;strokeColor=#7722ff;fontSize=11;"
        "dashed=1;dashPattern=8 6;fontColor=#330066;verticalAlign=middle;")
LEGEND = ("rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=top;spacingLeft=8;spacingTop=6;"
          "fillColor=#ffffff;strokeColor=#cccccc;fontSize=11;")

CTRL = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=block;strokeColor=#3b6fb0;"
        "strokeWidth=2;fontSize=9;fontColor=#28486e;")
LLM_E = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#2e7d32;"
         "strokeWidth=1.5;fontSize=9;fontColor=#2e7d32;")
CACHE_RW = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;startArrow=classic;endArrow=classic;"
            "strokeColor=#b85450;fontSize=9;fontColor=#7a2e2a;")
CACHE_R = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#b85450;"
           "fontSize=9;fontColor=#7a2e2a;")
SRC_E = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;startArrow=classic;endArrow=classic;"
         "strokeColor=#009999;fontSize=9;fontColor=#006666;")
OUT_E = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#d79b00;"
         "fontSize=9;fontColor=#8a6500;")
IN_E = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#6c8ebf;"
        "fontSize=9;fontColor=#28486e;")
DASH_E = ("edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;dashed=1;dashPattern=6 4;"
          "strokeColor=#9673a6;fontSize=9;fontColor=#6a4a86;")

# ---- title -------------------------------------------------------------------
node("t_title", "Anatomy of ARIA", "text;html=1;align=center;fontSize=24;fontStyle=1;", 520, 18, 460, 34)
node("t_sub", "Autonomous daily literature agent · an agentic orchestrated pipeline — G-Research (COM777)",
     "text;html=1;align=center;fontSize=12;fontColor=#555555;", 380, 52, 740, 20)

# ---- left column: input, trigger, memory, legend -----------------------------
node("topic_in", "Seed topic + researcher interests&#xa;(the client's research agenda)", INPUT, 40, 150, 250, 66)
node("trigger", "⏱ daily schedule&#xa;cron / Windows Task Scheduler (deployment)", TRIG, 40, 238, 250, 48)

node("mem_plane", "Long-term memory · aria_data/", PLANE.format(fill="#f5f5f5", stroke="#999999"), 40, 316, 272, 292)
node("sqlite_tag", bolt(16, "summary cache"), CACHE_TAG, 60, 350, 104, 26)
node("chroma_tag", bolt(16, "embedding cache"), CACHE_TAG, 176, 350, 116, 26)
node("sqlite_cyl", "SQLite&#xa;archive", CYL, 60, 382, 104, 94)
node("chroma_cyl", "ChromaDB&#xa;vectors", CYL, 178, 382, 104, 94)
node("seen_box", bolt(20, "seen-memory — dedupe cache"), CACHE_BOX, 60, 494, 222, 42)
node("digests_box", "digests/ — daily output", OUTPUT_BOX, 60, 546, 222, 40)

node("legend",
     "Legend&#xa;▸ blue arrow = orchestrator drives stage (order ①→⑦)&#xa;"
     "✦ green = stage calls the shared LLM service&#xa;⚡ gold = cache (skips repeat LLM / embed / fetch)&#xa;"
     "solid box = component · dashed = environment&#xa;cylinder = persistent store · purple = offline",
     LEGEND, 40, 624, 272, 150)

# ---- agent boundary + orchestrator hub + shared LLM service ------------------
node("agent", "ARIA agent",
     "rounded=1;whiteSpace=wrap;html=1;fillColor=#eaf2fb;strokeColor=#6c8ebf;verticalAlign=top;fontStyle=1;fontSize=15;arcSize=3;",
     340, 100, 820, 762)
node("core", "ARIA orchestrator&#xa;sequences · decides · resilient", HUB, 648, 418, 196, 96)
node("llm", "→ local Gemma (Ollama)", LLM_S, 648, 556, 196, 58)
node("budget", "budget guard · switches to Gemma before the Gemini quota", BUDGET, 648, 620, 196, 26)

# stages placed by affinity (near their external partner); order shown by ①..⑦
node("s_expand", star("① Expand queries"), RING, 668, 166, 156, 56)
node("s_fetch", "② Fetch papers + refs", RING, 966, 250, 164, 56)
node("s_ingest", "③ Ingest&#xa;dedupe · embed · archive", RING + "verticalAlign=bottom;spacingBottom=4;", 360, 244, 210, 76)
node("s_summ", star("④ Summarise · 6 dims"), RING, 360, 432, 182, 64)
node("s_chain", star("⑤ Build chains · grounding&#xa;(+ Semantic Scholar refs)"), RING, 360, 610, 182, 66)
node("s_compare", star("⑥ Compare"), RING, 646, 690, 156, 56)
node("s_digest", "⑦ Digest", RING, 958, 628, 164, 56)

node("resil", "Resilience — every stage is wrapped; a failure is recorded in digest.notes and the run "
              "continues, so a partial digest still emits.", NOTE, 356, 792, 372, 52)

# ---- right column: sources, consumer -----------------------------------------
node("src", "Literature sources · environment", PLANE.format(fill="#e6ffff", stroke="#009999"), 1200, 176, 272, 176)
node("arxiv", "arXiv", ENV.format(stroke="#009999"), 1216, 248, 118, 52)
node("s2", "Semantic&#xa;Scholar", ENV.format(stroke="#009999"), 1344, 248, 118, 52)

node("cons", "Consumer · environment", PLANE.format(fill="#fff2e6", stroke="#d79b00"), 1200, 470, 272, 232)
node("dg", "Daily digest&#xa;(JSON)", ENV.format(stroke="#d79b00"), 1216, 540, 116, 50)
node("dash", "Dashboard / API", ENV.format(stroke="#d79b00"), 1344, 540, 116, 50)
node("user", "Researcher",
     "shape=umlActor;whiteSpace=wrap;html=1;verticalLabelPosition=bottom;verticalAlign=top;fillColor=#ffffff;strokeColor=#d79b00;fontSize=11;",
     1316, 624, 40, 60)

# ---- offline evaluation band -------------------------------------------------
node("eval", "Evaluation harness · OFFLINE&#xa;gold lineages → exact-parent · edge-F1 · ROUGE-L · tier reliability · 3-evaluator study "
             "(reads built chains + digests)", EVAL, 340, 892, 820, 56)

# ---- logos -------------------------------------------------------------------
logo("lg_gemini", _embed("googlegemini_2025.svg", recolor="#1a73e8"), 662, 560, 118, 27)
logo("lg_ollama", _embed("ollama.svg"), 806, 578, 24, 24)
logo("lg_sqlite", _embed("sqlite.svg"), 94, 398, 36, 36)
logo("lg_hf", _embed("huggingface.svg"), 468, 250, 44, 44)
logo("lg_nvidia", _embed("nvidia.svg"), 514, 250, 44, 44)
logo("lg_python", _embed("python.svg"), 1112, 110, 30, 30)
logo("lg_arxiv", _embed("arxiv.svg"), 1300, 254, 26, 26)
logo("lg_s2", _embed("semanticscholar.svg"), 1428, 254, 26, 26)
logo("lg_fastapi", _embed("fastapi.svg"), 1428, 544, 24, 24)

# ---- edges -------------------------------------------------------------------
# inputs
edge("in_topic", "topic_in", "s_expand", IN_E, value="seed topic")
edge("in_trig", "trigger", "core", IN_E, value="triggers daily")
# control: orchestrator drives each stage
edge("c1", "core", "s_expand", CTRL)
edge("c2", "core", "s_fetch", CTRL)
# anchored + gutter-routed so control spokes skirt the central LLM stack and the
# left-hand stages instead of threading through them (auto-router picks bad paths here).
edge("c3", "core", "s_ingest", CTRL + "exitX=0.3;exitY=0;entryX=1;entryY=0.5;", points=[(704, 286)])
edge("c4", "core", "s_summ", CTRL + "exitX=0;exitY=0.4;entryX=1;entryY=0.5;")
edge("c5", "core", "s_chain", CTRL + "exitX=0;exitY=0.72;entryX=1;entryY=0.5;", points=[(600, 487), (600, 643)])
edge("c6", "core", "s_compare", CTRL + "exitX=0;exitY=1;entryX=0;entryY=0.5;", points=[(612, 540), (612, 718)])
edge("c7", "core", "s_digest", CTRL + "exitX=1;exitY=0.7;entryX=0;entryY=0.5;", points=[(900, 656)])
# shared LLM
edge("l0", "core", "llm", LLM_E, value="all LLM calls · budget-gated")
# caches (real readers/writers)
edge("k_ingest", "s_ingest", "mem_plane", CACHE_RW, value="read seen · write SQLite + Chroma")
edge("k_summ", "s_summ", "sqlite_cyl", CACHE_RW, value="read / write summaries", label_offset=(175, -30))
edge("k_chain", "s_chain", "chroma_cyl", CACHE_R, value="read vectors")
# sources / consumer
edge("src_e", "s_fetch", "src", SRC_E, value="query + fetch")
edge("out_e", "s_digest", "dg", OUT_E, value="emits")
edge("dg_dash", "dg", "dash", OUT_E)
edge("dash_user", "dash", "user", OUT_E, value="reads")
# offline eval + future-work feedback
edge("ev_e", "s_digest", "eval", DASH_E, value="chains + digests → offline eval",
     points=[(1040, 870)])
edge("fb_e", "user", "topic_in", DASH_E + "entryX=0.5;entryY=0;",
     value="relevance feedback (future work)", points=[(1484, 740), (1484, 88), (165, 88)])

# ---- assemble ----------------------------------------------------------------
DOC = (
    '<mxfile host="65bd71144e">\n'
    '    <diagram id="anatomy_of_aria" name="Anatomy of ARIA">\n'
    '        <mxGraphModel dx="254" dy="296" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
    'arrows="1" fold="1" page="1" pageScale="1" pageWidth="1500" pageHeight="1000" math="0" shadow="0">\n'
    '            <root>\n'
    '                <mxCell id="0"/>\n'
    '                <mxCell id="1" parent="0"/>\n'
    + "\n".join(CELLS) + "\n"
    '            </root>\n'
    '        </mxGraphModel>\n'
    '    </diagram>\n'
    '</mxfile>\n'
)
OUT = HERE / "anatomy_of_aria.drawio"
OUT.write_text(DOC, encoding="utf-8")
print(f"wrote {OUT}  ({len(DOC)} bytes, {len(CELLS)} cells)")
