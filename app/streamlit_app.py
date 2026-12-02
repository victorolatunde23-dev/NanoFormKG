"""NanoFormKG dashboard (Stage 12).

Run:  streamlit run app/streamlit_app.py

Tabs: Upload Paper | Extracted Data | Knowledge Graph | Query Assistant | Formulation Predictor
Expects artefacts produced by the CLI (``nanoformkg demo --offline`` gives a full synthetic set).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from nanoformkg.config import load_config
from nanoformkg.graph.builder import load_graph
from nanoformkg.schema import TARGET_COLUMNS

cfg = load_config()
st.set_page_config(page_title="NanoFormKG", layout="wide")
st.title("NanoFormKG")
st.caption("Knowledge graph-enhanced nanoparticle formulation discovery")

FORM_PATH = cfg.path("entities") / "formulations.csv"
GRAPH_PATH = cfg.path("graph") / "kg.json"
PRED_PATH = cfg.path("models") / "predictor.pkl"


@st.cache_data
def load_formulations() -> pd.DataFrame:
    return pd.read_csv(FORM_PATH) if FORM_PATH.exists() else pd.DataFrame()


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
if len(df) and (df.get("source") == "synthetic").any():
    st.warning("Showing SYNTHETIC demo data. Run the real pipeline (collect -> ingest -> extract) to replace it.")

tab_up, tab_data, tab_graph, tab_chat, tab_pred = st.tabs(
    ["Upload Paper", "Extracted Data", "Knowledge Graph", "Query Assistant", "Formulation Predictor"])

with tab_up:
    up = st.file_uploader("Upload a formulation paper (PDF)", type="pdf")
    use_llm = st.checkbox("Also run LLM extraction (needs ANTHROPIC_API_KEY)", value=False)
    if up is not None:
        from nanoformkg.extraction.table_normalizer import normalize_tables
        from nanoformkg.ingestion.pdf_loader import ingest_pdf
        from nanoformkg.ner.pipeline import NERPipeline
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / up.name
            p.write_bytes(up.getvalue())
            with st.spinner("Parsing PDF..."):
                paper, tables = ingest_pdf(p, cfg.path("extracted_text"), cfg.path("extracted_tables"))
        st.subheader(paper.title or paper.paper_id)
        st.write(paper.abstract[:1500] or "_No abstract detected_")
        res = NERPipeline(["rules", "llm"] if use_llm else ["rules"], cfg).process_paper(paper)
        ents = pd.DataFrame(res["entities"])
        if len(ents):
            st.markdown("**Entities**")
            st.dataframe(ents.groupby(["label", "normalized"]).size().rename("mentions").reset_index(),
                         width="stretch")
        recs, report = normalize_tables(tables, paper.paper_id, f"{paper.title} {paper.abstract}")
        st.markdown(f"**Formulations from tables** ({len(tables)} tables found)")
        st.dataframe(recs.dropna(axis=1, how="all"), width="stretch")
        if len(report):
            st.markdown("**Validation issues**")
            st.dataframe(report, width="stretch")
        st.markdown("**Formulations from text**")
        st.dataframe(pd.DataFrame(res["formulations"]).dropna(axis=1, how="all"), width="stretch")

with tab_data:
    if df.empty:
        st.info("No formulations yet. Run `nanoformkg extract` (or `nanoformkg demo --offline`).")
    else:
        c1, c2, c3 = st.columns(3)
        drugs = c1.multiselect("Drug", sorted(df.drug.dropna().unique()))
        polys = c2.multiselect("Polymer", sorted(df.polymer.dropna().unique()))
        meths = c3.multiselect("Method", sorted(df.method.dropna().unique()))
        view = df
        if drugs:
            view = view[view.drug.isin(drugs)]
        if polys:
            view = view[view.polymer.isin(polys)]
        if meths:
            view = view[view.method.isin(meths)]
        st.dataframe(view, width="stretch", height=420)
        st.download_button("Download CSV", view.to_csv(index=False), "formulations.csv")
        cv = cfg.path("models") / "cv_results.csv"
        if cv.exists():
            st.markdown("**5-fold CV results**")
            st.dataframe(pd.read_csv(cv).round(3), width="stretch")

with tab_graph:
    g = get_graph()
    if g is None:
        st.info("No graph yet. Run `nanoformkg build-graph`.")
    else:
        from nanoformkg.graph.visualize import subgraph_around, to_pyvis_html
        st.write(f"{g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
        ntype = st.selectbox("Centre node type", ["Drug", "Polymer", "Surfactant", "Method"])
        names = sorted(d["name"] for _, d in g.nodes(data=True) if d.get("type") == ntype)
        if names:
            name = st.selectbox("Centre node", names)
            radius = st.slider("Radius (hops)", 1, 3, 2)
            sub = subgraph_around(g, f"{ntype}:{name}", radius, max_nodes=250)
            html = to_pyvis_html(sub)  # labels are HTML-escaped in to_pyvis_html
            if hasattr(st, "iframe"):
                st.iframe(html, height=720)
            else:  # older Streamlit
                import streamlit.components.v1 as components
                components.html(html, height=720, scrolling=True)

with tab_chat:
    if get_graph() is None:
        st.info("Build the graph first.")
    else:
        if "chat" not in st.session_state:
            st.session_state.chat = []
        for role, msg in st.session_state.chat:
            st.chat_message(role).markdown(msg)
        q = st.chat_input("Ask about formulations, e.g. 'Which polymers give the best EE for curcumin?'")
        if q:
            st.session_state.chat.append(("user", q))
            st.chat_message("user").markdown(q)
            with st.spinner("Retrieving from graph and literature..."):
                ans = get_rag().ask(q)
            st.chat_message("assistant").markdown(ans.answer)
            with st.expander("Evidence"):
                st.write("Linked entities:", ans.entities)
                st.write("\n".join(f"- {f}" for f in ans.graph_facts))
                if len(ans.table):
                    st.dataframe(ans.table, width="stretch")
                for p in ans.passages:
                    st.caption(f"[{p['paper_id']}] score={p['score']:.3f}")
                    st.write(p["text"][:600])
            st.session_state.chat.append(("assistant", ans.answer))

with tab_pred:
    pred = get_predictor()
    if pred is None or df.empty:
        st.info("No trained predictor. Run `nanoformkg train`.")
    else:
        c1, c2 = st.columns(2)
        opts = lambda c: [None] + sorted(df[c].dropna().unique())
        drug = c1.selectbox("Drug", opts("drug")[1:])
        polymer = c1.selectbox("Polymer", opts("polymer")[1:])
        surf = c1.selectbox("Surfactant", opts("surfactant"))
        method = c1.selectbox("Method", opts("method")[1:])
        drug_mg = c2.number_input("Drug amount (mg)", 0.0, 1000.0, 5.0)
        poly_mg = c2.number_input("Polymer amount (mg)", 0.0, 5000.0, 50.0)
        surf_pct = c2.number_input("Surfactant (%)", 0.0, 20.0, 1.0)
        son = c2.number_input("Sonication time (min)", 0.0, 120.0, 2.0)
        rpm = c2.number_input("Mixing rate (rpm)", 0.0, 5000.0, 500.0)
        if st.button("Predict"):
            row = pd.DataFrame([{"drug": drug, "polymer": polymer, "surfactant": surf, "method": method,
                                 "drug_conc_mg": drug_mg, "polymer_conc_mg": poly_mg, "surfactant_conc_pct": surf_pct,
                                 "sonication_time_min": son, "mixing_rate_rpm": rpm, "ph": 7.0, "temperature_c": 25.0}])
            out = pred.predict(row).iloc[0]
            labels = {"size_nm": ("Predicted Size", "nm"), "pdi": ("Predicted PDI", ""),
                      "zeta_mv": ("Predicted Zeta", "mV"), "ee_pct": ("Predicted EE", "%")}
            cols = st.columns(4)
            for col, t in zip(cols, TARGET_COLUMNS):
                if f"pred_{t}" in out:
                    name, unit = labels[t]
                    col.metric(name, f"{out[f'pred_{t}']:.3g} {unit}")
            st.caption(f"Model: {pred.model_name}. See the Extracted Data tab for cross-validated error.")
