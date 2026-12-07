"""NanoFormKG dashboard (Stage 12) - dark "lab terminal" edition.

Run from the repository root (so .streamlit/config.toml applies):

    streamlit run app/streamlit_app.py

Tabs: 01 Ingest | 02 Dataset | 03 Extraction QA | 04 Graph | 05 Query | 06 Predict | 07 Design | 08 Models
Expects artefacts produced by the CLI (``nanoformkg demo --offline`` gives a full synthetic set).
"""

from __future__ import annotations

import html
import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from nanoformkg.config import load_config
from nanoformkg.graph.builder import load_graph
from nanoformkg.schema import TARGET_COLUMNS

cfg = load_config()
st.set_page_config(page_title="NanoFormKG // terminal", page_icon="⬢", layout="wide")

FORM_PATH = cfg.path("entities") / "formulations.csv"
VALID_PATH = cfg.path("entities") / "validation_report.csv"
GRAPH_PATH = cfg.path("graph") / "kg.json"
PRED_PATH = cfg.path("models") / "predictor.pkl"
CV_PATH = cfg.path("models") / "cv_results.csv"
GOLD_SCORES = cfg.path("entities").parent / "gold" / "extraction_scores.csv"
TEXT_DIR = cfg.path("extracted_text")

GREEN, CYAN, PINK, AMBER, VIOLET, GREY = "#39ff88", "#00e5ff", "#ff3d7f", "#ffb000", "#c77dff", "#5c6b7a"
NEON = [GREEN, CYAN, PINK, AMBER, VIOLET, "#7c8cff", "#ff8c42", "#b8ff3d"]
UNITS = {"size_nm": "nm", "pdi": "", "zeta_mv": "mV", "ee_pct": "%"}
LABELS = {"size_nm": "SIZE", "pdi": "PDI", "zeta_mv": "ZETA", "ee_pct": "EE"}

# ---------------------------------------------------------------------------------------------- theme
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;800&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select, label, p, li, h1, h2, h3, h4,
[data-testid="stMetricValue"], [data-baseweb="tab"], [data-testid="stSidebar"] {{
  font-family: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', Consolas, monospace !important; }}
.stApp {{ background: radial-gradient(ellipse at 15% -10%, #0f2230 0%, #070b10 55%) fixed; }}
.stApp::before {{ content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background: repeating-linear-gradient(0deg, rgba(255,255,255,.018) 0 1px, transparent 1px 3px); }}
[data-testid="stSidebar"] {{ background: #05080c; border-right: 1px solid #16202b; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; }}
h1, h2, h3 {{ color: #e6edf3 !important; letter-spacing: .02em; }}
.nf-banner pre {{ color: {GREEN}; text-shadow: 0 0 6px rgba(57,255,136,.55); font-size: 12px;
  line-height: 1.15; margin: 0; white-space: pre; background: transparent; border: none; padding: 0; overflow: hidden; }}
.nf-sub {{ color: {GREY}; font-size: 12px; margin: 4px 0 14px 0; }}
.nf-sub b {{ color: {CYAN}; font-weight: 600; }}
.nf-cursor::after {{ content: "█"; color: {GREEN}; animation: nfblink 1s steps(1) infinite; margin-left: 2px; }}
@keyframes nfblink {{ 50% {{ opacity: 0; }} }}
.nf-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin: 6px 0 14px 0; }}
.nf-card {{ position: relative; border: 1px solid #1a2633; border-radius: 3px; padding: 10px 12px 9px 12px;
  background: linear-gradient(180deg, #0c131b 0%, #091017 100%); }}
.nf-card::before, .nf-card::after {{ content: ""; position: absolute; width: 8px; height: 8px; border-color: var(--c); }}
.nf-card::before {{ top: -1px; left: -1px; border-top: 2px solid; border-left: 2px solid; }}
.nf-card::after {{ bottom: -1px; right: -1px; border-bottom: 2px solid; border-right: 2px solid; }}
.nf-card .k {{ color: {GREY}; font-size: 10.5px; letter-spacing: .14em; text-transform: uppercase; }}
.nf-card .v {{ color: var(--c); font-size: 24px; font-weight: 800; line-height: 1.25;
  text-shadow: 0 0 12px var(--c); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.nf-card .v small {{ font-size: 12px; color: #8b97a3; text-shadow: none; font-weight: 400; }}
.nf-card .s {{ color: #8b97a3; font-size: 11px; }}
.nf-h {{ color: #e6edf3; font-weight: 800; font-size: 14px; letter-spacing: .12em; text-transform: uppercase;
  margin: 18px 0 6px 0; border-bottom: 1px dashed #1f2d3a; padding-bottom: 4px; }}
.nf-h span {{ color: {GREEN}; text-shadow: 0 0 8px rgba(57,255,136,.6); }}
.nf-h em {{ color: {GREY}; font-style: normal; font-weight: 400; font-size: 11px; letter-spacing: .04em;
  text-transform: none; margin-left: 8px; }}
.nf-term {{ background: #04070a; border: 1px solid #16202b; border-left: 3px solid var(--c, {GREEN});
  padding: 10px 14px; color: #a8f0c6; white-space: pre-wrap; font-size: 12.5px; border-radius: 2px; margin: 4px 0 10px 0; }}
.nf-term .p {{ color: {GREEN}; }}
.nf-term .w {{ color: {AMBER}; }}
.nf-term .e {{ color: {PINK}; }}
.nf-tag {{ display: inline-block; padding: 0 6px; margin-right: 6px; border: 1px solid; border-radius: 2px; font-size: 11px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 2px; border-bottom: 1px solid #16202b; }}
.stTabs [data-baseweb="tab"] {{ text-transform: uppercase; letter-spacing: .08em; font-size: 12px;
  padding: 6px 12px; color: {GREY}; }}
.stTabs [aria-selected="true"] {{ color: {GREEN} !important; text-shadow: 0 0 8px rgba(57,255,136,.7); }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  background: transparent; border: 1px solid {GREEN}; color: {GREEN}; text-transform: uppercase;
  letter-spacing: .1em; border-radius: 2px; }}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
  background: rgba(57,255,136,.08); box-shadow: 0 0 14px rgba(57,255,136,.35); color: {GREEN}; border-color: {GREEN}; }}
[data-testid="stDataFrame"] {{ border: 1px solid #16202b; }}
[data-testid="stExpander"] details {{ border-color: #16202b; }}
code {{ color: {CYAN} !important; background: #0a1118 !important; }}
</style>
""", unsafe_allow_html=True)

BANNER = r"""
 _   _                   _____                     _  ______
| \ | | __ _ _ __   ___ |  ___|__  _ __ _ __ ___  | |/ / ___|
|  \| |/ _` | '_ \ / _ \| |_ / _ \| '__| '_ ` _ \ | ' / |  _
| |\  | (_| | | | | (_) |  _| (_) | |  | | | | | || . \ |_| |
|_| \_|\__,_|_| |_|\___/|_|  \___/|_|  |_| |_| |_||_|\_\____|
"""


def esc(v) -> str:
    return html.escape(str(v))


def card(key: str, value, sub: str = "", color: str = GREEN, unit: str = "") -> str:
    u = f" <small>{esc(unit)}</small>" if unit else ""
    return (f'<div class="nf-card" style="--c:{color}"><div class="k">{esc(key)}</div>'
            f'<div class="v">{esc(value)}{u}</div><div class="s">{esc(sub)}</div></div>')


def cards(items: list[str]) -> None:
    st.markdown(f'<div class="nf-grid">{"".join(items)}</div>', unsafe_allow_html=True)


def section(title: str, note: str = "") -> None:
    n = f"<em>// {esc(note)}</em>" if note else ""
    st.markdown(f'<div class="nf-h"><span>▌</span> {esc(title)}{n}</div>', unsafe_allow_html=True)


def term(lines: list[str] | str, color: str = GREEN) -> None:
    """Terminal-style block. ``lines`` must already be escaped if they carry markup."""
    body = "\n".join(lines) if isinstance(lines, list) else lines
    st.markdown(f'<div class="nf-term" style="--c:{color}">{body}</div>', unsafe_allow_html=True)


def neon(chart: alt.Chart) -> alt.Chart:
    mono = "JetBrains Mono, Consolas, monospace"
    return (chart.configure(background="transparent", font=mono)
            .configure_axis(labelColor="#8b97a3", titleColor="#c9d1d9", gridColor="#16202b", domainColor="#1f2d3a",
                            tickColor="#1f2d3a", labelFont=mono, titleFont=mono)
            .configure_legend(labelColor="#c9d1d9", titleColor="#8b97a3", labelFont=mono, titleFont=mono)
            .configure_title(color="#e6edf3", font=mono, anchor="start")
            .configure_view(stroke=None)
            .configure_range(category=NEON))


def show_chart(chart) -> None:
    st.altair_chart(neon(chart), theme=None, width="stretch")


def fmt(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{digits}g}" if isinstance(v, (float, np.floating)) else str(v)


# ---------------------------------------------------------------------------------------------- data
@st.cache_data
def load_formulations() -> pd.DataFrame:
    if not FORM_PATH.exists():
        return pd.DataFrame()
    from nanoformkg.cli import _load_formulations
    try:
        return _load_formulations(cfg)  # adds new columns + derived ratio / logP
    except SystemExit:
        return pd.DataFrame()


@st.cache_data
def load_csv(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_resource
def get_graph():
    return load_graph(GRAPH_PATH) if GRAPH_PATH.exists() else None


@st.cache_resource
def get_rag():
    from nanoformkg.cli import build_rag
    return build_rag(cfg, use_llm=True)


@st.cache_resource
def get_predictor():
    from nanoformkg.prediction.predictor import FormulationPredictor
    return FormulationPredictor.load(PRED_PATH) if PRED_PATH.exists() else None


df = load_formulations()
g = get_graph()
pred = get_predictor()
n_papers_text = len(list(TEXT_DIR.glob("*.json"))) if TEXT_DIR.exists() else 0
synthetic = len(df) > 0 and (df.get("source") == "synthetic").any()

# ---------------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="nf-h"><span>▌</span> sys://artifacts</div>', unsafe_allow_html=True)
    rows = []
    for name, p in [("formulations", FORM_PATH), ("validation", VALID_PATH), ("graph", GRAPH_PATH),
                    ("predictor", PRED_PATH), ("cv_results", CV_PATH), ("gold_scores", GOLD_SCORES)]:
        ok = p.exists()
        tag = '<span class="p">[ OK ]</span>' if ok else '<span class="e">[MISS]</span>'
        rows.append(f"{tag} {esc(name)}")
    term(rows)
    if len(df) and "source" in df:
        st.markdown('<div class="nf-h"><span>▌</span> source mix</div>', unsafe_allow_html=True)
        mix = df["source"].fillna("?").value_counts()
        term([f'{esc(str(k)[:9]).ljust(9).replace(" ", "&nbsp;")} {"█" * max(1, int(10 * v / mix.max()))} {v}'
              for k, v in mix.items()], CYAN)
    st.markdown('<div class="nf-h"><span>▌</span> cmd</div>', unsafe_allow_html=True)
    term(['<span class="p">$</span> nanoformkg extract', '<span class="p">$</span> nanoformkg train \\',
          '&nbsp;&nbsp;--group-col paper_id', '<span class="p">$</span> nanoformkg design \\',
          '&nbsp;&nbsp;--drug Curcumin \\', '&nbsp;&nbsp;--constraint size_nm:100:200'], GREY)
    if st.button("flush caches"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

# ---------------------------------------------------------------------------------------------- header
banner = "<br>".join(esc(line).replace(" ", "&nbsp;") for line in BANNER.strip("\n").splitlines())
st.markdown(f'<div class="nf-banner"><pre>{banner}</pre></div>', unsafe_allow_html=True)
mode = "SYNTHETIC DEMO DATA" if synthetic else "literature data"
st.markdown(f'<div class="nf-sub">&gt; knowledge-graph formulation discovery // dataset: <b>{esc(mode)}</b> '
            f'// model: <b>{esc(pred.model_name if pred else "none")}</b><span class="nf-cursor"></span></div>',
            unsafe_allow_html=True)
if synthetic:
    st.warning("Showing SYNTHETIC demo data. Run the real pipeline (collect -> ingest -> extract) to replace it.")

verified_share = None
if len(df) and "verified" in df and (df.get("source") == "llm").any():
    v = df.loc[df["source"] == "llm", "verified"].astype(str).str.lower()
    verified_share = (v == "true").mean()
cards([
    card("papers", df["paper_id"].nunique() if len(df) else 0, f"{n_papers_text} ingested", CYAN),
    card("formulations", len(df), f"{df['drug'].nunique() if len(df) else 0} drugs", GREEN),
    card("kg nodes", g.number_of_nodes() if g is not None else "—", "entities", VIOLET),
    card("kg edges", g.number_of_edges() if g is not None else "—", "relations", VIOLET),
    card("verified", f"{verified_share:.0%}" if verified_share is not None else "—", "LLM rows checked vs text", AMBER),
    card("targets", len(pred.models) if pred else 0, "with 90% intervals" if pred else "train first", PINK),
])

tabs = st.tabs(["01 ▸ ingest", "02 ▸ dataset", "03 ▸ extraction qa", "04 ▸ graph", "05 ▸ query",
                "06 ▸ predict", "07 ▸ design", "08 ▸ models"])
tab_up, tab_data, tab_qa, tab_graph, tab_chat, tab_pred, tab_design, tab_models = tabs

# ---------------------------------------------------------------------------------------------- 01 ingest
with tab_up:
    section("ingest paper", "PDF -> text, tables, entities, formulations")
    up = st.file_uploader("drop a formulation paper (PDF)", type="pdf")
    use_llm = st.checkbox("also run the open-weight LLM committee (extractor -> grounder -> judge; needs the "
                          "model server, see `nanoformkg llm-check`)", value=False)
    if up is not None:
        from nanoformkg.extraction.table_normalizer import normalize_tables
        from nanoformkg.ingestion.pdf_loader import ingest_pdf
        from nanoformkg.ner.pipeline import NERPipeline
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / up.name
            p.write_bytes(up.getvalue())
            with st.spinner("parsing PDF..."):
                paper, tables = ingest_pdf(p, cfg.path("extracted_text"), cfg.path("extracted_tables"))
        section(paper.title or paper.paper_id)
        term(esc(paper.abstract[:1500]) or "<span class='w'>no abstract detected</span>", CYAN)
        res = NERPipeline(["rules", "llm"] if use_llm else ["rules"], cfg).process_paper(paper)
        ents = pd.DataFrame(res["entities"])
        if len(ents):
            section("entities")
            st.dataframe(ents.groupby(["label", "normalized"]).size().rename("mentions").reset_index(), width="stretch")
        recs, report = normalize_tables(tables, paper.paper_id, f"{paper.title} {paper.abstract}")
        section("formulations from tables", f"{len(tables)} tables found")
        st.dataframe(recs.dropna(axis=1, how="all"), width="stretch")
        if len(report):
            section("validation issues")
            st.dataframe(report, width="stretch")
        section("formulations from text")
        st.dataframe(pd.DataFrame(res["formulations"]).dropna(axis=1, how="all"), width="stretch")

# ---------------------------------------------------------------------------------------------- 02 dataset
with tab_data:
    if df.empty:
        st.info("No formulations yet. Run `nanoformkg extract` (or `nanoformkg demo --offline`).")
    else:
        section("query dataset")
        c1, c2, c3, c4 = st.columns(4)
        drugs = c1.multiselect("drug", sorted(df.drug.dropna().unique()))
        polys = c2.multiselect("polymer", sorted(df.polymer.dropna().unique()))
        meths = c3.multiselect("method", sorted(df.method.dropna().unique()))
        srcs = c4.multiselect("source", sorted(df.source.dropna().unique())) if "source" in df else []
        view = df
        for col, sel in (("drug", drugs), ("polymer", polys), ("method", meths), ("source", srcs)):
            if sel:
                view = view[view[col].isin(sel)]
        cards([card(LABELS[t], fmt(view[t].median()), f"median · n={view[t].notna().sum()}", c, UNITS[t])
               for t, c in zip(TARGET_COLUMNS, [CYAN, GREEN, AMBER, PINK]) if t in view])
        st.dataframe(view, width="stretch", height=380)
        st.download_button("download csv", view.to_csv(index=False), "formulations.csv")

        section("distributions")
        c1, c2 = st.columns(2)
        sz = view.dropna(subset=["size_nm"])
        if len(sz):
            with c1:
                show_chart(alt.Chart(sz).mark_bar(color=CYAN, opacity=.85).encode(
                    x=alt.X("size_nm:Q", bin=alt.Bin(maxbins=40), title="size (nm)"),
                    y=alt.Y("count():Q", title="formulations")).properties(height=260, title="particle size"))
        ee = view.dropna(subset=["ee_pct", "polymer"])
        if len(ee):
            with c2:
                show_chart(alt.Chart(ee).mark_boxplot(size=18, color=GREEN, median={"color": "#070b10"}).encode(
                    x=alt.X("polymer:N", sort="-y", title=None), y=alt.Y("ee_pct:Q", title="EE (%)"),
                    color=alt.Color("polymer:N", legend=None)).properties(height=260, title="EE by polymer"))
        both = view.dropna(subset=["size_nm", "ee_pct"])
        if len(both):
            show_chart(alt.Chart(both).mark_circle(size=55, opacity=.8).encode(
                x=alt.X("size_nm:Q", scale=alt.Scale(type="log"), title="size (nm, log)"),
                y=alt.Y("ee_pct:Q", title="EE (%)"), color=alt.Color("method:N", title="method"),
                tooltip=["formulation_id", "paper_id", "drug", "polymer", "surfactant", "method", "size_nm", "pdi",
                         "ee_pct"]).properties(height=330, title="size vs encapsulation").interactive())

# ---------------------------------------------------------------------------------------------- 03 extraction qa
with tab_qa:
    if df.empty:
        st.info("Nothing extracted yet.")
    else:
        llm = df[df.get("source") == "llm"] if "source" in df else df.iloc[0:0]
        ver = llm["verified"].astype(str).str.lower() if "verified" in llm else pd.Series(dtype=str)
        valid = load_csv(str(VALID_PATH))
        judged = llm["judge_decision"].fillna("—") if "judge_decision" in llm else pd.Series(dtype=str)
        cards([
            card("llm rows", len(llm), "accepted by the committee", CYAN),
            card("verified", int((ver == "true").sum()), "numbers + quote found in text", GREEN),
            card("flagged", int((ver == "false").sum()), "check these first", PINK),
            card("judge: revised", int((judged == "revise").sum()), f"{int((judged == 'accept').sum())} accepted as-is",
                 VIOLET),
            card("rule issues", len(valid), "implausible values", AMBER),
        ])
        audit_path = cfg.path("entities") / "llm_audit.jsonl"
        if audit_path.exists():
            section("judge log", "every candidate the extractor proposed, with the final decision")
            aud = pd.read_json(audit_path, lines=True)
            if len(aud):
                aud["applied"] = aud["applied"].apply(lambda a: ", ".join(a) if isinstance(a, list) else a)
                aud["unsupported"] = aud["grounding"].apply(
                    lambda g: ", ".join(f"{x['field']}:{x['status']}" for x in g if x.get("status") != "supported")
                    if isinstance(g, list) else "")
                dec = aud["decision"].value_counts()
                term([f'<span class="{"e" if k == "reject" else "p"}">{esc(k):<9}</span> '
                      f'{"█" * max(1, int(30 * v / dec.max()))} {v}' for k, v in dec.items()], VIOLET)
                st.dataframe(aud[["paper_id", "formulation_id", "decision", "rationale", "applied", "unsupported"]],
                             width="stretch", height=260)
        section("verification console", "LLM rows whose numbers or quote were not found in the paper")
        flagged = llm[ver == "false"] if len(llm) else llm
        if len(flagged):
            cols = ["formulation_id", "paper_id", "drug", "polymer", "size_nm", "ee_pct", "verification_notes",
                    "grounding_flags", "judge_decision"]
            st.dataframe(flagged[[c for c in cols if c in flagged]], width="stretch", height=260)
        elif len(llm):
            term('<span class="p">✓ all LLM rows verified against their source text</span>')
        else:
            term('<span class="w">no LLM rows: run `nanoformkg extract --backends rules,llm` to get evidence and '
                 'verification</span>', AMBER)

        with_ev = df[df["evidence"].notna()] if "evidence" in df else df.iloc[0:0]
        if len(with_ev):
            section("evidence inspector", "the sentence the value was read from")
            fid = st.selectbox("formulation", with_ev["formulation_id"].tolist())
            r = with_ev[with_ev["formulation_id"] == fid].iloc[0]
            ok = str(r.get("verified")).lower() == "true"
            status = '<span class="p">[VERIFIED]</span>' if ok else '<span class="e">[UNVERIFIED]</span>'
            fields = "  ".join(f"{k}={fmt(r.get(k))}" for k in
                               ["drug", "polymer", "method", "size_nm", "pdi", "zeta_mv", "ee_pct"] if k in r)
            notes = "; ".join(str(x) for x in (r.get("verification_notes"), r.get("grounding_flags"),
                                               r.get("judge_rationale")) if pd.notna(x) and x) or None
            term([f'{status} <span class="p">{esc(r.get("paper_id"))}</span>', esc(fields), "",
                  f'"{esc(r.get("evidence"))}"'] + ([f'<span class="w"># {esc(notes)}</span>'] if pd.notna(notes) and notes else []),
                 GREEN if ok else PINK)

        if len(valid):
            section("validation report", "rule-based plausibility checks")
            st.dataframe(valid, width="stretch", height=220)

        section("gold-set accuracy", "precision / recall / F1 per field against your hand-corrected papers")
        gold = load_csv(str(GOLD_SCORES))
        if len(gold):
            st.dataframe(gold.round(3), width="stretch")
            f1 = [c for c in gold.columns if c.lower() in ("f1", "f1_score")]
            if f1 and "field" in gold:
                show_chart(alt.Chart(gold).mark_bar(color=GREEN).encode(
                    x=alt.X(f"{f1[0]}:Q", scale=alt.Scale(domain=[0, 1]), title="F1"),
                    y=alt.Y("field:N", sort="-x", title=None)).properties(height=24 * len(gold) + 30))
        else:
            term(['<span class="w">no gold scores yet</span>',
                  '<span class="p">$</span> nanoformkg annotate --n 30',
                  '# correct data/gold/gold_template.csv by hand, save as gold.csv',
                  '<span class="p">$</span> nanoformkg eval-extraction'], AMBER)

# ---------------------------------------------------------------------------------------------- 04 graph
with tab_graph:
    if g is None:
        st.info("No graph yet. Run `nanoformkg build-graph`.")
    else:
        from nanoformkg.graph.visualize import subgraph_around, to_pyvis_html
        types = pd.Series([d.get("type") for _, d in g.nodes(data=True)]).value_counts()
        cards([card(t, n, "nodes", c) for (t, n), c in zip(types.items(), NEON)])
        c1, c2, c3 = st.columns([1, 2, 1])
        ntype = c1.selectbox("centre type", ["Drug", "Polymer", "Surfactant", "Method"])
        names = sorted(d["name"] for _, d in g.nodes(data=True) if d.get("type") == ntype)
        if names:
            name = c2.selectbox("centre node", names)
            radius = c3.slider("radius (hops)", 1, 3, 2)
            center = f"{ntype}:{name}"
            sub = subgraph_around(g, center, radius, max_nodes=250)
            section(f"ego graph :: {name}", f"{sub.number_of_nodes()} nodes, {sub.number_of_edges()} edges")
            try:
                page = to_pyvis_html(sub, dark=True, center=center)  # labels HTML-escaped inside
            except ImportError:
                st.info("Install pyvis for the interactive graph: pip install pyvis")
            else:
                if hasattr(st, "iframe"):
                    st.iframe(page, height=720)
                else:  # older Streamlit
                    import streamlit.components.v1 as components
                    components.html(page, height=720, scrolling=True)

# ---------------------------------------------------------------------------------------------- 05 query
with tab_chat:
    if g is None:
        st.info("Build the graph first.")
    else:
        section("graph-rag console", "entities -> graph facts + literature passages -> answer")
        if "chat" not in st.session_state:
            st.session_state.chat = []
        for role, msg in st.session_state.chat:
            st.chat_message(role).markdown(msg)
        q = st.chat_input("> ask, e.g. which polymers give the best EE for curcumin?")
        if q:
            st.session_state.chat.append(("user", q))
            st.chat_message("user").markdown(q)
            with st.spinner("retrieving from graph and literature..."):
                ans = get_rag().ask(q)
            st.chat_message("assistant").markdown(ans.answer)
            with st.expander("evidence trace"):
                term([f'<span class="p">entities</span> {esc(ans.entities)}'] +
                     [f"- {esc(f)}" for f in ans.graph_facts], CYAN)
                if ans.claims:
                    term([f'<span class="{"p" if c.get("supported") else "e"}">'
                          f'{"[GROUNDED]" if c.get("supported") else "[UNSUPPORTED]"}</span> {esc(c.get("claim"))}'
                          for c in ans.claims], GREEN)
                if len(ans.table):
                    st.dataframe(ans.table, width="stretch")
                for p in ans.passages:
                    term([f'<span class="p">[{esc(p["paper_id"])}]</span> score={p["score"]:.3f}', esc(p["text"][:600])],
                         GREY)
            st.session_state.chat.append(("assistant", ans.answer))


# ---------------------------------------------------------------------------------------------- 06 predict
def _opts(col: str, none: bool = False) -> list:
    vals = sorted(df[col].dropna().astype(str).unique()) if col in df else []
    return ([None] if none else []) + vals


def _med(col: str, default: float) -> float:
    v = df[col].median() if col in df else np.nan
    return float(v) if pd.notna(v) else default


with tab_pred:
    if pred is None or df.empty:
        st.info("No trained predictor. Run `nanoformkg train`.")
    else:
        section("formulation input", "blank optional fields are imputed from the data")
        c1, c2, c3 = st.columns(3)
        drug = c1.selectbox("drug", _opts("drug"))
        polymer = c1.selectbox("polymer", _opts("polymer"))
        surf = c1.selectbox("surfactant", _opts("surfactant", True))
        method = c1.selectbox("method", _opts("method"))
        solvent = c1.selectbox("organic solvent", _opts("organic_solvent", True))
        drug_mg = c2.number_input("drug amount (mg)", 0.0, 1000.0, 5.0)
        poly_mg = c2.number_input("polymer amount (mg)", 0.0, 5000.0, 50.0)
        surf_pct = c2.number_input("surfactant (% w/v)", 0.0, 20.0, 1.0)
        son = c2.number_input("sonication (min)", 0.0, 120.0, 2.0)
        rpm = c2.number_input("mixing rate (rpm)", 0.0, 5000.0, 500.0)
        end = c3.selectbox("polymer end group", _opts("polymer_end_group", True))
        mw = c3.number_input("polymer MW (kDa, 0 = unknown)", 0.0, 500.0, 0.0)
        la = c3.number_input("lactide % (PLGA, 0 = n/a)", 0.0, 100.0, 0.0)
        oa = c3.number_input("organic:aqueous (v/v, 0 = unknown)", 0.0, 5.0, 0.0)
        logp = df.loc[df["drug"] == drug, "drug_logp"].dropna() if "drug_logp" in df else pd.Series(dtype=float)
        if st.button("run prediction"):
            row = pd.DataFrame([{
                "drug": drug, "polymer": polymer, "surfactant": surf, "method": method, "organic_solvent": solvent,
                "polymer_end_group": end, "drug_conc_mg": drug_mg, "polymer_conc_mg": poly_mg,
                "surfactant_conc_pct": surf_pct, "sonication_time_min": son, "mixing_rate_rpm": rpm,
                "ph": 7.0, "temperature_c": 25.0, "polymer_mw_kda": mw or np.nan, "la_pct": la or np.nan,
                "organic_aqueous_ratio": oa or np.nan,
                "drug_polymer_ratio": drug_mg / poly_mg if poly_mg else np.nan,
                "drug_logp": float(logp.iloc[0]) if len(logp) else np.nan}])
            out = pred.predict(row).iloc[0]
            section("model output", f"{pred.model_name} · 90% conformal intervals from cross-validation")
            cards([card(LABELS[t], fmt(out[f"pred_{t}"]),
                        f"90% [{fmt(out.get(f'lo_{t}'))}, {fmt(out.get(f'hi_{t}'))}]", c, UNITS[t])
                   for t, c in zip(TARGET_COLUMNS, [CYAN, GREEN, AMBER, PINK]) if f"pred_{t}" in out])
            iv = pd.DataFrame([{"target": LABELS[t], "pred": out[f"pred_{t}"], "lo": out.get(f"lo_{t}"),
                                "hi": out.get(f"hi_{t}")} for t in TARGET_COLUMNS if f"pred_{t}" in out])
            charts = []
            for _, r in iv.iterrows():
                base = alt.Chart(pd.DataFrame([r]))
                charts.append((base.mark_rule(color=GREY, strokeWidth=3).encode(
                    x=alt.X("lo:Q", title=None, scale=alt.Scale(zero=False)), x2="hi:Q")
                    + base.mark_point(shape="diamond", size=180, filled=True, color=GREEN).encode(x="pred:Q")
                ).properties(height=40, width=220, title=r["target"]))
            if charts:
                show_chart(alt.hconcat(*charts))
            # nearest real formulations: what the prediction leans on
            X = pred.featurizer.transform(df)
            x = pred.featurizer.transform(row)
            sd = X.std(0) + 1e-9
            dist = np.sqrt((((X - x) / sd) ** 2).sum(1))
            near = df.assign(distance=dist).nsmallest(5, "distance")
            section("nearest known formulations", "large distances = extrapolation, trust the interval less")
            cols = ["distance", "formulation_id", "paper_id", "drug", "polymer", "surfactant", "method",
                    *TARGET_COLUMNS]
            st.dataframe(near[[c for c in cols if c in near]].round(3), width="stretch")

# ---------------------------------------------------------------------------------------------- 07 design
with tab_design:
    if pred is None or df.empty:
        st.info("No trained predictor. Run `nanoformkg train`.")
    else:
        from nanoformkg.design import DesignSpec, suggest_formulations
        section("design next experiments", "Bayesian optimisation: expected improvement × P(constraints)")
        with st.form("design_form"):
            c1, c2, c3 = st.columns(3)
            d_drug = c1.selectbox("drug", _opts("drug"), key="d_drug")
            d_obj = c1.selectbox("objective", list(pred.models), index=list(pred.models).index("ee_pct")
                                 if "ee_pct" in pred.models else 0)
            d_dir = c1.radio("direction", ["maximise", "minimise"], horizontal=True)
            d_method = c1.selectbox("fix method", _opts("method", True))
            use_size = c2.checkbox("constrain size", value=True)
            size_rng = c2.slider("size window (nm)", 10, 1000, (100, 200), step=10)
            use_pdi = c2.checkbox("constrain PDI", value=True)
            pdi_max = c2.slider("max PDI", 0.05, 0.6, 0.25, step=0.01)
            use_zeta = c3.checkbox("constrain |zeta| ≥", value=False)
            zeta_min = c3.slider("min |zeta| (mV)", 0, 50, 20)
            n_sug = c3.slider("suggestions", 3, 25, 10)
            n_cand = c3.select_slider("candidate pool", [500, 1000, 2000, 4000], value=2000)
            go = st.form_submit_button("optimise")
        if go:
            cons = {}
            if use_size and "size_nm" in pred.models and d_obj != "size_nm":
                cons["size_nm"] = (float(size_rng[0]), float(size_rng[1]))
            if use_pdi and "pdi" in pred.models and d_obj != "pdi":
                cons["pdi"] = (None, float(pdi_max))
            if use_zeta and "zeta_mv" in pred.models and d_obj != "zeta_mv":
                # |zeta| >= z is two-sided; use the sign that dominates this drug's data
                sign = np.sign(df["zeta_mv"].median()) or -1
                cons["zeta_mv"] = (float(zeta_min), None) if sign > 0 else (None, -float(zeta_min))
            spec = DesignSpec(drug=d_drug, objective=d_obj, maximize=d_dir == "maximise", constraints=cons,
                              fixed={"method": d_method} if d_method else {})
            try:
                with st.spinner(f"scoring {n_cand} candidates..."):
                    st.session_state.design_result = (spec, suggest_formulations(pred, df, spec, n_suggest=n_sug,
                                                                          n_candidates=n_cand))
            except ValueError as e:
                st.error(str(e))
        if "design_result" in st.session_state:
            spec, res = st.session_state.design_result
            if res.empty:
                st.warning("No candidates generated.")
            else:
                o = spec.objective
                top = res.iloc[0]
                cards([
                    card("best observed", fmt(top["best_observed"]), f"{o} · {spec.drug} · feasible", GREY, UNITS.get(o, "")),
                    card("top suggestion", fmt(top[f"pred_{o}"]),
                         f"90% [{fmt(top.get(f'lo_{o}'))}, {fmt(top.get(f'hi_{o}'))}]", GREEN, UNITS.get(o, "")),
                    card("P(constraints)", f"{top['p_constraints']:.0%}", " & ".join(spec.constraints) or "none", CYAN),
                    card("extrapolations", int(res["outside_data"].sum()), f"of {len(res)} suggestions", PINK),
                ])
                plot = res.assign(rank=np.arange(1, len(res) + 1),
                                  label=res["polymer"].astype(str) + " / " + res["method"].astype(str))
                show_chart(alt.Chart(plot).mark_circle(opacity=.9, stroke="#070b10").encode(
                    x=alt.X("p_constraints:Q", scale=alt.Scale(domain=[0, 1.02]), title="P(constraints met)",
                          axis=alt.Axis(format="%", tickCount=6)),
                    y=alt.Y(f"pred_{o}:Q", scale=alt.Scale(zero=False), title=f"predicted {o}"),
                    size=alt.Size("acquisition:Q", legend=None, scale=alt.Scale(range=[80, 700])),
                    color=alt.Color("outside_data:N", scale=alt.Scale(domain=[False, True], range=[GREEN, PINK]),
                                    title="extrapolation"),
                    tooltip=["rank", "label", f"pred_{o}", "p_constraints", "acquisition", "novelty"]
                ).properties(height=320, title="candidate frontier (bubble = acquisition)"))
                show = ["polymer", "surfactant", "method", "organic_solvent", "polymer_mw_kda", "la_pct",
                        "drug_conc_mg", "polymer_conc_mg", "drug_polymer_ratio", "surfactant_conc_pct",
                        "sonication_time_min", f"pred_{o}", f"lo_{o}", f"hi_{o}",
                        *[f"pred_{c}" for c in spec.constraints], "p_constraints", "acquisition", "novelty",
                        "outside_data", "new_combination", "nearest_known"]
                st.dataframe(res[[c for c in show if c in res]].round(3), width="stretch")
                st.download_button("download suggestions", res.to_csv(index=False), "design_suggestions.csv")
                term(['<span class="w"># read me</span>',
                      "suggestions are hypotheses ranked by expected gain, not guarantees.",
                      "pink = far from any reported formulation (novelty > 2): the model is extrapolating.",
                      "test a few, add the results to formulations.csv, retrain, repeat."], AMBER)

# ---------------------------------------------------------------------------------------------- 08 models
with tab_models:
    cv = load_csv(str(CV_PATH))
    if cv.empty:
        st.info("No CV results. Run `nanoformkg train`.")
    else:
        section("cross-validation benchmark", "5-fold; use --group-col paper_id for leave-papers-out")
        fus = cv[cv["features"] == "fusion"] if "features" in cv else cv
        best = fus.loc[fus.groupby("target")["r2_mean"].idxmax()]
        cards([card(f"{LABELS.get(r.target, r.target)} R²", f"{r.r2_mean:.2f}",
                    f"{r.model} · MAE {r.mae_mean:.3g}", c) for r, c in zip(best.itertuples(), [CYAN, GREEN, AMBER, PINK])])
        c1, c2 = st.columns(2)
        with c1:
            show_chart(alt.Chart(fus).mark_bar().encode(
                x=alt.X("model:N", title=None), y=alt.Y("r2_mean:Q", title="R²"), color=alt.Color("model:N", legend=None),
                column=alt.Column("target:N", title=None, header=alt.Header(labelColor="#c9d1d9")),
                tooltip=["target", "model", "r2_mean", "mae_mean", "n"]).properties(width=90, height=220,
                                                                                    title="R² by model"))
        if "pi90_coverage" in fus:
            with c2:
                cov = fus.dropna(subset=["pi90_coverage"])
                rule = alt.Chart(pd.DataFrame({"y": [0.9]})).mark_rule(color=AMBER, strokeDash=[4, 4]).encode(y="y:Q")
                pts = alt.Chart(cov).mark_point(filled=True, size=110).encode(
                    x=alt.X("target:N", title=None), y=alt.Y("pi90_coverage:Q", scale=alt.Scale(domain=[0.5, 1]),
                                                             title="90% interval coverage"),
                    color=alt.Color("model:N"), tooltip=["target", "model", "pi90_coverage", "pi90_halfwidth"])
                show_chart((pts + rule).properties(height=260, title="calibration (target 0.90)"))
        if "features" in cv and cv["features"].nunique() > 1:
            section("ablation", "which feature blocks matter")
            ab = cv.groupby(["features", "target"])["r2_mean"].max().reset_index()
            show_chart(alt.Chart(ab).mark_bar().encode(
                y=alt.Y("features:N", title=None), x=alt.X("r2_mean:Q", title="best R²"),
                color=alt.Color("features:N", legend=None), row=alt.Row("target:N", title=None,
                                                                         header=alt.Header(labelColor="#c9d1d9")),
            ).properties(height=90, width=520))
        section("raw table")
        st.dataframe(cv.round(3), width="stretch")
