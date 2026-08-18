"""Builder for the Azure deployment architecture figure (docs/diagrams/azure_deployment.drawio).

This is a DESIGNED / TARGET deployment of ARIA on Azure (not provisioned) — it maps each
runtime component of the local system onto the Azure service that would host it:

    aria-daily-job         Container Apps Job (scheduled cron)  ← the orchestrator pipeline
    aria-dashboard         Container App with HTTPS ingress     ← FastAPI dashboard
    gemma-fallback         Container App, GPU workload profile  ← local Gemma via Ollama
    Azure Files            aria_data (SQLite · ChromaDB · seen)  ← persistent volume
    Azure Blob Storage     digests/ JSON                         ← daily output
    Azure Key Vault        GEMINI_API_KEY · S2 key               ← secrets (was .env)
    Azure Container Reg.   aria image                            ← pulled by the env
    Azure Monitor / App Insights / Log Analytics                 ← observability
    Google Gemini, arXiv, Semantic Scholar                       ← third-party APIs (egress)

Regenerate then render-check with render_check.js:
    ./venv/Scripts/python.exe docs/diagrams/build_azure.py
"""
from __future__ import annotations

import base64
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
LOGO_DIR = HERE / "logos_color"
IMG_STYLE = ("shape=image;html=1;imageAspect=1;aspect=fixed;verticalAlign=top;"
             "image=data:image/svg+xml,{b64}")
CELLS: list[str] = []


def _embed(fn):
    return base64.b64encode((LOGO_DIR / fn).read_bytes()).decode("ascii")


def node(cid, value, style, x, y, w, h):
    CELLS.append(
        f'                <mxCell id="{cid}" value="{value}" style="{style}" parent="1" vertex="1">\n'
        f'                    <mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/>\n'
        f'                </mxCell>')


def tile(cid, name, subtype, style, x, y, w, h):
    val = (f'&lt;b&gt;{name}&lt;/b&gt;&lt;br&gt;'
           f'&lt;font color=&quot;#5a5a5a&quot; style=&quot;font-size:9px&quot;&gt;{subtype}&lt;/font&gt;')
    node(cid, val, style + "verticalAlign=middle;", x, y, w, h)


def logo(cid, fn, x, y, w, h):
    node(cid, "", IMG_STYLE.format(b64=_embed(fn)), x, y, w, h)


def edge(eid, src, tgt, style, value="", points=None):
    val = f'value="{value}" ' if value else ""
    head = (f'                <mxCell id="{eid}" {val}style="{style}" parent="1" '
            f'source="{src}" target="{tgt}" edge="1">')
    if points:
        pts = "".join(f'\n                            <mxPoint x="{px}" y="{py}"/>' for px, py in points)
        geo = ('\n                    <mxGeometry relative="1" as="geometry">'
               f'\n                        <Array as="points">{pts}\n                        </Array>'
               '\n                    </mxGeometry>')
    else:
        geo = '\n                    <mxGeometry relative="1" as="geometry"/>'
    CELLS.append(head + geo + '\n                </mxCell>')


# ---- styles ------------------------------------------------------------------
SUB = ("rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=8 6;fillColor=#f3f9ff;"
       "strokeColor=#0078D4;verticalAlign=top;fontStyle=1;fontSize=13;arcSize=2;fontColor=#004578;")
CAE = ("rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=6 5;fillColor=#e6f2fb;"
       "strokeColor=#0063B1;verticalAlign=top;fontStyle=1;fontSize=12;arcSize=3;fontColor=#004578;")
EXTP = ("rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=6 5;fillColor=#fafafa;"
        "strokeColor=#999999;verticalAlign=top;fontStyle=1;fontSize=12;arcSize=4;fontColor=#555555;")
COMPUTE = "rounded=1;whiteSpace=wrap;html=1;fillColor=#deecf9;strokeColor=#0078D4;fontSize=11;arcSize=8;"
DATA = "rounded=1;whiteSpace=wrap;html=1;fillColor=#d6f0ec;strokeColor=#008272;fontSize=11;arcSize=8;"
SEC = "rounded=1;whiteSpace=wrap;html=1;fillColor=#fde7d9;strokeColor=#D83B01;fontSize=11;arcSize=8;"
OBS = "rounded=1;whiteSpace=wrap;html=1;fillColor=#eadcf3;strokeColor=#5C2D91;fontSize=11;arcSize=8;"
OBSBOX = ("rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=6 5;fillColor=#f5eefb;strokeColor=#5C2D91;"
          "verticalAlign=top;fontStyle=1;fontSize=12;arcSize=4;fontColor=#3d1d61;")
DEVOPS = "rounded=1;whiteSpace=wrap;html=1;fillColor=#eaeaea;strokeColor=#605e5c;fontSize=11;arcSize=8;"
EXT = "rounded=1;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor=#888888;fontSize=11;arcSize=8;"
NOTE = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#fbfbe6;strokeColor=#c9b458;fontSize=9;"
        "fontColor=#6a5d00;align=center;dashed=1;dashPattern=3 3;")
ACTOR = ("shape=umlActor;whiteSpace=wrap;html=1;verticalLabelPosition=bottom;verticalAlign=top;"
         "fillColor=#ffffff;strokeColor=#888888;fontSize=11;")
LEGEND = ("rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=top;spacingLeft=8;spacingTop=6;"
          "fillColor=#ffffff;strokeColor=#cccccc;fontSize=10;")

BLUE_E = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#0078D4;fontSize=9;fontColor=#004578;"
DATA_E = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;startArrow=classic;endArrow=classic;strokeColor=#008272;fontSize=9;fontColor=#00605a;"
DATA_R = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#008272;fontSize=9;fontColor=#00605a;"
SEC_E = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#D83B01;fontSize=9;fontColor=#9a2c00;"
OBS_E = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=open;dashed=1;dashPattern=4 4;strokeColor=#5C2D91;fontSize=9;fontColor=#5C2D91;"
EXT_E = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#888888;fontSize=9;fontColor=#555555;"
GREY_E = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=classic;strokeColor=#605e5c;fontSize=9;fontColor=#3a3a3a;"

# ---- title -------------------------------------------------------------------
node("t_title", "ARIA — Azure Cloud Deployment Architecture",
     "text;html=1;align=center;fontSize=22;fontStyle=1;", 470, 22, 640, 32)
logo("lg_azure", "azure.svg", 430, 20, 34, 34)
node("t_sub", "Daily literature-monitoring agent · designed target deployment on Azure (Azure for Students subscription)",
     "text;html=1;align=center;fontColor=#555555;fontSize=12;", 360, 56, 760, 20)

# ---- external (left, outside Azure) ------------------------------------------
node("extp", "External to Azure", EXTP, 30, 140, 285, 400)
node("researcher", "Researcher", ACTOR, 130, 172, 40, 56)
node("ext_hdr", "Third-party APIs (HTTPS egress)", "text;html=1;align=left;fontSize=10;fontColor=#666666;fontStyle=2;", 46, 262, 260, 18)
tile("gemini", "Google Gemini 2.5 Flash", "primary LLM · REST API", EXT, 46, 284, 253, 46)
tile("arxiv", "arXiv", "papers API", EXT, 46, 338, 121, 44)
tile("s2", "Semantic Scholar", "references API", EXT, 178, 338, 121, 44)
tile("github", "GitHub", "source · Actions CI/CD", DEVOPS, 46, 396, 253, 48)

# ---- Azure subscription ------------------------------------------------------
node("sub", "Azure Subscription · Azure for Students          Resource Group: rg-aria", SUB, 340, 116, 1200, 604)

# Container Apps Environment
node("cae", "Container Apps Environment (VNet-integrated)", CAE, 366, 176, 548, 402)
tile("job", "aria-daily-job",
     "Container Apps Job · daily cron 06:00 UTC — the orchestrator pipeline (expand → fetch → ingest → summarise → chain → compare → digest)",
     COMPUTE, 392, 232, 496, 78)
tile("dash", "aria-dashboard", "Container App · HTTPS ingress · FastAPI", COMPUTE, 392, 336, 236, 66)
tile("gemma", "gemma-fallback", "Container App · GPU (NC-T4) · Ollama", COMPUTE, 652, 336, 236, 66)
node("cae_note", "all containers pull images from ACR ↓", "text;html=1;align=left;fontSize=9;fontColor=#777777;", 392, 430, 300, 16)

tile("acr", "Azure Container Registry", "aria container image", DEVOPS, 366, 616, 250, 62)

# Security + data cluster
tile("kv", "Azure Key Vault", "GEMINI_API_KEY · SEMANTIC_SCHOLAR key", SEC, 980, 190, 250, 60)
tile("mi", "Managed Identity", "secretless access to Key Vault + Storage", SEC, 980, 264, 250, 46)
tile("files", "Azure Files (persistent volume)", "aria_data: SQLite · ChromaDB · seen-memory", DATA, 980, 330, 250, 70)
tile("blob", "Azure Blob Storage", "digests/ — daily JSON output", DATA, 980, 416, 250, 58)
node("data_note", "scale-up path → Azure Database for PostgreSQL · Azure AI Search (managed vector store)",
     NOTE, 980, 490, 250, 52)

# Observability cluster (grouped so one telemetry edge feeds it)
node("obs", "Observability", OBSBOX, 1258, 182, 272, 232)
tile("mon", "Azure Monitor", "metrics · alerts", OBS, 1272, 220, 244, 52)
tile("appins", "Application Insights", "distributed traces · logs", OBS, 1272, 280, 244, 52)
tile("logaw", "Log Analytics", "workspace · KQL queries", OBS, 1272, 340, 244, 52)

# ---- legend ------------------------------------------------------------------
node("legend",
     "Legend&#xa;&lt;font color=&quot;#0078D4&quot;&gt;■&lt;/font&gt; Compute (Container Apps)   "
     "&lt;font color=&quot;#008272&quot;&gt;■&lt;/font&gt; Data / Storage&#xa;"
     "&lt;font color=&quot;#D83B01&quot;&gt;■&lt;/font&gt; Security   "
     "&lt;font color=&quot;#5C2D91&quot;&gt;■&lt;/font&gt; Observability   "
     "&lt;font color=&quot;#605e5c&quot;&gt;■&lt;/font&gt; DevOps&#xa;"
     "dashed box = trust/network boundary&#xa;"
     "&lt;i&gt;Designed target architecture — not provisioned (resource-access limited)&lt;/i&gt;",
     LEGEND, 30, 566, 285, 120)

# ---- edges -------------------------------------------------------------------
# CI/CD
edge("e_gh_acr", "github", "acr", GREY_E, value="push image")
edge("e_acr_job", "acr", "job", GREY_E, value="pull image / deploy")
# consumer
edge("e_user", "researcher", "dash", EXT_E, value="HTTPS · view digests", points=[(345, 200)])
# secrets
edge("e_kv", "job", "kv", SEC_E + "exitX=1;exitY=0.12;entryX=0;entryY=0.5;", value="get secrets (MI)")
edge("e_mi", "mi", "kv", SEC_E)
# LLM + sources (egress)
edge("e_gemini", "job", "gemini", BLUE_E, value="primary LLM")
edge("e_arxiv", "job", "arxiv", BLUE_E, value="fetch papers")
edge("e_s2", "job", "s2", BLUE_E, value="references")
edge("e_gemma", "job", "gemma", BLUE_E, value="on quota → local Gemma")
# data
edge("e_files", "job", "files", DATA_E + "exitX=1;exitY=0.7;entryX=0;entryY=0.5;", value="read/write")
edge("e_blob", "job", "blob", DATA_R + "exitX=1;exitY=0.95;entryX=0;entryY=0.4;", value="write digest")
edge("e_dash_blob", "dash", "blob", DATA_R + "exitX=0.5;exitY=1;entryX=0;entryY=0.85;",
     value="read digests", points=[(510, 530), (955, 530)])
# observability — one telemetry edge from the whole environment, routed along the top
edge("e_tel", "cae", "obs", OBS_E + "exitX=0.92;exitY=0;entryX=0.5;entryY=0;",
     value="telemetry + logs", points=[(940, 158), (1394, 158)])

# ---- assemble ----------------------------------------------------------------
DOC = (
    '<mxfile host="65bd71144e">\n'
    '    <diagram id="azure_deployment" name="Azure Deployment">\n'
    '        <mxGraphModel dx="254" dy="296" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
    'arrows="1" fold="1" page="1" pageScale="1" pageWidth="1560" pageHeight="760" math="0" shadow="0">\n'
    '            <root>\n'
    '                <mxCell id="0"/>\n'
    '                <mxCell id="1" parent="0"/>\n'
    + "\n".join(CELLS) + "\n"
    '            </root>\n'
    '        </mxGraphModel>\n'
    '    </diagram>\n'
    '</mxfile>\n'
)
OUT = HERE / "azure_deployment.drawio"
OUT.write_text(DOC, encoding="utf-8")
print(f"wrote {OUT}  ({len(DOC)} bytes, {len(CELLS)} cells)")
