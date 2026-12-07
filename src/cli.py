"""Command-line entry point: ``nanoformkg <command>`` (or ``python -m nanoformkg.cli``).

Commands follow the pipeline order:
  collect      search Europe PMC, download open-access full texts (XML) (Stage 1)
  ingest       PDFs / XML -> text JSON + raw table CSVs                 (Stage 1)
  extract      NER/LLM + table normalisation -> formulations.csv        (Stages 2-3)
  annotate     write a gold-set template of N papers to correct by hand
  eval-extraction  score formulations.csv against the corrected gold set
  build-graph  formulations.csv -> KG (node-link JSON, Cypher, Neo4j)   (Stage 4)
  embed-kge    KG embeddings (spectral | node2vec | PyKEEN comparison)  (Stage 5)
  embed-chem   ChemBERTa embeddings for drugs and excipients            (Stage 6)
  train        fusion features + 5-fold CV benchmark + final models     (Stages 7-8)
  gnn          GraphSAGE / GAT / GCN link prediction                    (Stage 9)
  ask          Graph-RAG question answering                             (Stage 10)
  design       suggest next formulations to try (Bayesian optimisation)
  llm-check    test that the three open-weight models (extractor, grounder, judge) respond
  demo         run everything on SYNTHETIC data                         (all)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .config import load_config
from .utils import get_logger, has_module, read_json, write_json

log = get_logger("nanoformkg")


def _formulations_path(cfg) -> Path:
    return cfg.path("entities") / "formulations.csv"


def cmd_collect(cfg, args):
    from .ingestion.collector import collect
    collect(args.query or cfg.get("collection.query"), cfg.path("raw_pdfs"),
            args.max_results or cfg.get("collection.max_results"), cfg.get("collection.open_access_only", True))


def cmd_ingest(cfg, args):
    from .ingestion.pdf_loader import ingest_file
    folder = Path(args.input or cfg.path("raw_pdfs"))
    docs = sorted(list(folder.glob("*.pdf")) + list(folder.glob("*.xml")))
    if not docs:
        log.warning("No .pdf or .xml files in %s", folder)
    for p in docs:
        try:
            paper, tables = ingest_file(p, cfg.path("extracted_text"), cfg.path("extracted_tables"),
                                       cfg.get("ingestion.text_backend"), cfg.get("ingestion.table_backends"))
            log.info("%s -> %s (%d tables)", p.name, paper.paper_id, len(tables))
        except Exception as exc:
            log.error("Failed on %s: %s", p.name, exc)


def _tables_text(table_dir: Path, paper_id: str) -> str:
    """A paper's extracted tables as captioned CSV text (LLM input)."""
    parts = []
    for p in sorted(table_dir.glob(f"{paper_id}_t*.csv")):
        cap = p.with_suffix(".caption.txt")
        caption = cap.read_text(encoding="utf-8") if cap.exists() else p.stem
        parts.append(f"{caption}\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def merge_extractions(tables: pd.DataFrame, texts: pd.DataFrame) -> pd.DataFrame:
    """One set of rows per paper, by preference: LLM rows (read text + tables, so they know which drug
    a table row is) > rule-based table rows > the rule-based text summary row."""
    from .schema import FORMULATION_COLUMNS
    tables = tables.reindex(columns=FORMULATION_COLUMNS)
    texts = texts.reindex(columns=FORMULATION_COLUMNS)
    llm = texts[texts["source"] == "llm"]
    llm_papers = set(llm["paper_id"])
    tab = tables[~tables["paper_id"].isin(llm_papers)]
    summary = texts[(texts["source"] != "llm") & ~texts["paper_id"].isin(llm_papers | set(tab["paper_id"]))]
    return pd.concat([llm, tab, summary], ignore_index=True)


def cmd_extract(cfg, args):
    from .extraction.table_normalizer import normalize_table_dir
    from .extraction.validation import validate_dataframe
    from .ner.pipeline import NERPipeline, _is_fatal_api_error
    from .schema import Paper

    backends = args.backends.split(",") if args.backends else cfg.get("ner.backends")
    ner = NERPipeline(backends, cfg)
    cache_path = cfg.path("entities") / "llm_cache.json"
    llm_cache = None
    audit_path = cfg.path("entities") / "llm_audit.jsonl"
    if "llm" in backends:
        from .ner.llm_extractor import PROMPT_VERSION
        models = ner.llm.models
        stored = {} if args.refresh_llm or not cache_path.exists() else read_json(cache_path)
        if stored and (stored.get("version") != PROMPT_VERSION or stored.get("models") != models):
            log.warning("LLM cache was made with another prompt or other models; those papers will be extracted "
                        "again with: %s", models)
            stored = {}
        llm_cache = stored.get("papers", {})
        log.info("LLM committee: %s", models)
    text_forms, ent_rows = [], []
    docs = sorted(cfg.path("extracted_text").glob("*.json"))
    for i, p in enumerate(docs, 1):
        paper = Paper(**{k: v for k, v in read_json(p).items() if k in Paper.__dataclass_fields__})
        if llm_cache is not None and paper.paper_id not in llm_cache:
            log.info("LLM extraction %d/%d: %s", i, len(docs), paper.paper_id)
        try:
            res = ner.process_paper(paper, _tables_text(cfg.path("extracted_tables"), paper.paper_id), llm_cache)
        except Exception as exc:
            if _is_fatal_api_error(exc):
                sys.exit(f"Stopping LLM extraction: {exc}\nCheck the model servers with `nanoformkg llm-check`. "
                         "Results so far are cached; rerun the same command afterwards and finished papers "
                         "are skipped.")
            raise
        if llm_cache is not None:
            write_json({"version": PROMPT_VERSION, "models": models, "papers": llm_cache}, cache_path)  # resumable
        if res.get("llm_audit"):
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(audit_path, "a", encoding="utf-8") as fh:
                fh.writelines(json.dumps(a, ensure_ascii=False, default=str) + "\n" for a in res["llm_audit"])
        write_json(res, cfg.path("entities") / f"{paper.paper_id}_entities.json")
        text_forms += res["formulations"]
        ent_rows += [{**e, "paper_id": paper.paper_id} for e in res["entities"]]
    tables = normalize_table_dir(cfg.path("extracted_tables"), cfg.path("extracted_text"))
    merged = merge_extractions(tables, pd.DataFrame(text_forms))
    allf, report = validate_dataframe(_enrich(cfg, merged))
    out = _formulations_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    allf.to_csv(out, index=False)
    pd.DataFrame(ent_rows).to_csv(cfg.path("entities") / "entities.csv", index=False)
    report.to_csv(cfg.path("entities") / "validation_report.csv", index=False)
    by_source = allf["source"].value_counts().to_dict()
    log.info("Wrote %d formulations to %s (%d validation issues; by source: %s)", len(allf), out, len(report), by_source)


def _enrich(cfg, df: pd.DataFrame) -> pd.DataFrame:
    """Derived variables (drug:polymer ratio, drug logP); keeps values that are already present."""
    from .chemistry.descriptors import LogPResolver, enrich_formulations
    from .chemistry.smiles import SmilesResolver
    emb = cfg.path("embeddings")
    use_pc = bool(cfg.get("chemistry.use_pubchem"))
    resolver = LogPResolver(SmilesResolver(emb / "smiles_cache.json", use_pubchem=use_pc), use_pc,
                            emb / "logp_cache.json")
    return enrich_formulations(df, resolver)


def cmd_annotate(cfg, args):
    from .evaluation.extraction_eval import annotation_template
    pred = _load_formulations(cfg, args.input)
    out = Path(args.out) if args.out else cfg.path("entities").parent / "gold" / "gold_template.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    ingested = [p.stem for p in cfg.path("extracted_text").glob("*.json")]
    tmpl = annotation_template(pred, args.n, args.seed, ingested or None)
    tmpl.to_csv(out, index=False)
    print(f"Wrote {len(tmpl)} rows from {tmpl['paper_id'].nunique()} papers to {out}.\n"
          "Correct the rows against each paper (fix values, fill blanks, delete non-formulations, add missed "
          f"rows; papers where nothing was extracted have one blank row), then save it as {out.with_name('gold.csv')} and run "
          "`nanoformkg eval-extraction`.")


def cmd_eval_extraction(cfg, args):
    from .evaluation.extraction_eval import evaluate_extraction
    gold_path = Path(args.gold) if args.gold else cfg.path("entities").parent / "gold" / "gold.csv"
    if not gold_path.exists():
        sys.exit(f"{gold_path} not found. Run `nanoformkg annotate` and correct the template first.")
    gold = pd.read_csv(gold_path)
    pred = pd.read_csv(args.pred) if args.pred else pd.read_csv(_formulations_path(cfg))
    per_field, summary = evaluate_extraction(gold, pred, rel_tol=args.rel_tol)
    out = gold_path.with_name("extraction_scores.csv")
    per_field.to_csv(out, index=False)
    print(per_field.round(3).to_string(index=False))
    print("\n" + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary.items()))
    if "verified" in pred.columns:
        v = pred[pred["source"] == "llm"]["verified"]
        if len(v):
            print(f"LLM rows whose numbers were all found in the paper text: {v.astype(str).eq('True').mean():.0%}")


def _load_formulations(cfg, path=None) -> pd.DataFrame:
    p = Path(path) if path else _formulations_path(cfg)
    if not p.exists():
        sys.exit(f"{p} not found. Run `nanoformkg extract` or `nanoformkg demo` first.")
    from .schema import FORMULATION_COLUMNS
    df = pd.read_csv(p)
    extra = [c for c in df.columns if c not in FORMULATION_COLUMNS]
    df = df.reindex(columns=FORMULATION_COLUMNS + extra)  # older CSVs gain the new (empty) columns
    return _enrich(cfg, df)


def cmd_build_graph(cfg, args):
    from .graph.builder import KnowledgeGraphBuilder, save_graph
    from .graph.neo4j_export import export_to_neo4j, write_cypher

    df = _load_formulations(cfg, args.input)
    b = KnowledgeGraphBuilder()
    meta = cfg.path("raw_pdfs") / "metadata.json"
    if meta.exists():
        for r in read_json(meta):
            b.add_paper(str(r["paper_id"]), r.get("title", ""), r.get("doi"), r.get("year"))
    g = b.add_formulations(df).build()
    save_graph(g, cfg.path("graph") / "kg.json")
    write_cypher(g, cfg.path("graph") / "kg.cypher")
    write_json(b.stats(), cfg.path("graph") / "stats.json")
    log.info("Graph: %s", json.dumps(b.stats()))
    if args.neo4j:
        export_to_neo4j(g, cfg.get("graph.neo4j.uri"), cfg.get("graph.neo4j.user"))


def cmd_embed_kge(cfg, args):
    from .graph.builder import load_graph, without_relations
    g = load_graph(cfg.path("graph") / "kg.json")
    g_struct = without_relations(g)  # leakage-free view for property prediction
    out = cfg.path("embeddings")
    if args.method == "pykeen":
        from .kge.pykeen_models import compare_models
        print(compare_models(g, cfg.get("kge.models"), cfg.get("kge.dims"), cfg.get("kge.epochs"), out))
        return
    if args.method == "node2vec":
        from .kge.node2vec_embed import node2vec_embeddings
        n2v = cfg.get("kge.node2vec")
        store = node2vec_embeddings(g_struct, n2v["dim"], n2v["walk_length"], n2v["num_walks"], n2v["p"], n2v["q"])
    else:
        from .kge.spectral import spectral_embeddings
        store = spectral_embeddings(g_struct, args.dim)
    store.save(out / "kge.pkl")
    log.info("Saved %s embeddings (%d entities, dim %d)", store.method, len(store.vectors), store.dim)


def cmd_embed_chem(cfg, args):
    from .chemistry.embeddings import ChemicalEmbedder, save_embeddings
    from .chemistry.smiles import SmilesResolver
    df = _load_formulations(cfg, args.input)
    resolver = SmilesResolver(cfg.path("embeddings") / "smiles_cache.json", use_pubchem=cfg.get("chemistry.use_pubchem"))
    emb = ChemicalEmbedder(args.backend, cfg.get("chemistry.chemberta_model"), resolver)
    drugs = emb.embed_names(df["drug"].dropna().unique())
    excip = emb.embed_names(pd.concat([df["polymer"], df["surfactant"]]).dropna().unique())
    save_embeddings(drugs, cfg.path("embeddings") / "drug_embeddings.pkl")
    save_embeddings(excip, cfg.path("embeddings") / "excipient_embeddings.pkl")
    log.info("Saved %d drug and %d excipient embeddings (%s, dim %d)", len(drugs), len(excip), emb.backend, emb.dim)


def _featurizer_factory(cfg, use_chem=True, use_kge=True):
    from .chemistry.embeddings import load_embeddings
    from .kge.store import EmbeddingStore
    from .prediction.features import FusionFeaturizer
    emb_dir = cfg.path("embeddings")
    chem = {}
    for f in ("drug_embeddings.pkl", "excipient_embeddings.pkl"):
        if use_chem and (emb_dir / f).exists():
            chem.update(load_embeddings(emb_dir / f))
    kge = EmbeddingStore.load(emb_dir / "kge.pkl") if use_kge and (emb_dir / "kge.pkl").exists() else None
    return lambda: FusionFeaturizer(chem or None, kge, use_chem=bool(chem), use_kge=kge is not None)


def cmd_train(cfg, args):
    from .prediction.cv import benchmark
    from .prediction.models import available_models
    from .prediction.predictor import FormulationPredictor
    df = _load_formulations(cfg, args.input)
    models = [m for m in (args.models.split(",") if args.models else cfg.get("prediction.models"))
              if m in available_models()]
    targets = cfg.get("prediction.targets")
    rows = []
    ablations = {"fusion": (True, True), "experimental_only": (False, False), "chem+exp": (True, False),
                 "kge+exp": (False, True)} if args.ablation else {"fusion": (True, True)}
    for name, (c, k) in ablations.items():
        res = benchmark(df, targets, models, _featurizer_factory(cfg, c, k), cfg.get("prediction.n_splits"),
                        cfg.get("prediction.random_state"), group_col=args.group_col)
        res.insert(0, "features", name)
        rows.append(res)
    res = pd.concat(rows, ignore_index=True)
    out = cfg.path("models")
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "cv_results.csv", index=False)
    pd.set_option("display.width", 200)
    cols = ["features", "target", "model", "n", "mae_mean", "rmse_mean", "r2_mean", "pi90_coverage", "pi90_halfwidth"]
    print(res[[c for c in cols if c in res]].round(3).to_string(index=False))
    print("\npi90_coverage should be close to 0.90; pi90_halfwidth is the typical ± of the 90% interval.")
    from .prediction.models import MULTITASK_MODELS
    single = res[(res.features == "fusion") & ~res.model.isin(MULTITASK_MODELS)]
    best = single.groupby("model")["r2_mean"].mean().idxmax()
    pred = FormulationPredictor(_featurizer_factory(cfg)(), best, targets, group_col=args.group_col).fit(df)
    pred.save(out / "predictor.pkl")
    log.info("Saved final %s predictor to %s", best, out / "predictor.pkl")


def cmd_gnn(cfg, args):
    from .gnn.link_prediction import GNNLinkPredictor
    from .graph.builder import load_graph
    g = load_graph(cfg.path("graph") / "kg.json")
    rows = []
    for arch in (args.archs.split(",") if args.archs else cfg.get("gnn.architectures")):
        p = GNNLinkPredictor(arch=arch, hidden=cfg.get("gnn.hidden"), epochs=cfg.get("gnn.epochs"), lr=cfg.get("gnn.lr")).fit(g)
        rows.append(p.metrics)
        if args.drug:
            print(f"[{arch}] top polymers for {args.drug}: {p.rank_polymers(args.drug)}")
    res = pd.DataFrame(rows)
    res.to_csv(cfg.path("models") / "gnn_results.csv", index=False)
    print(res.round(3).to_string(index=False))


def build_rag(cfg, use_llm: bool = True):
    from .graph.builder import load_graph
    from .rag.embedder import build_embedder
    from .rag.graphrag import GraphRAG
    from .rag.vector_store import build_vector_store
    from .schema import Paper
    g = load_graph(cfg.path("graph") / "kg.json")
    llm = checker = None
    if use_llm:
        from .llm.roles import build_role
        try:
            llm = build_role(cfg, cfg.get("rag.answer_role") or "extractor")
            if cfg.get("rag.check_answer", True):
                checker = build_role(cfg, cfg.get("rag.check_role") or "grounder")
        except Exception as exc:
            log.warning("LLM unavailable (%s); answering with evidence only.", exc)
    rag = GraphRAG(g, build_embedder(cfg.get("rag.embedder")), build_vector_store(cfg.get("rag.vector_store")),
                   llm, cfg.get("rag.top_k"), checker=checker)
    papers = [Paper(**{k: v for k, v in read_json(p).items() if k in Paper.__dataclass_fields__})
              for p in sorted(cfg.path("extracted_text").glob("*.json"))]
    rag.index_papers(papers)
    return rag


def cmd_ask(cfg, args):
    rag = build_rag(cfg, use_llm=not args.no_llm)
    ans = rag.ask(args.question)
    print(ans.answer)
    if len(ans.table):
        print("\nMatching formulations:\n", ans.table.head(10).to_string(index=False))


def _parse_constraint(text: str) -> tuple[str, tuple[float | None, float | None]]:
    """``size_nm:100:200`` -> 100 <= size <= 200; ``pdi::0.2`` -> pdi <= 0.2; ``zeta_mv:20:`` -> >= 20."""
    parts = text.split(":")
    if len(parts) != 3:
        sys.exit(f"Bad --constraint '{text}'. Use target:min:max, e.g. size_nm:100:200 or pdi::0.2")
    lo, hi = (float(v) if v.strip() else None for v in parts[1:])
    return parts[0], (lo, hi)


def cmd_design(cfg, args):
    from .design import DesignSpec, suggest_formulations
    from .prediction.predictor import FormulationPredictor
    pkl = cfg.path("models") / "predictor.pkl"
    if not pkl.exists():
        sys.exit(f"{pkl} not found. Run `nanoformkg train` first.")
    pred = FormulationPredictor.load(pkl)
    df = _load_formulations(cfg, args.input)
    fixed = {}
    for kv in args.fix or []:
        k, v = kv.split("=", 1)
        try:
            fixed[k] = float(v)
        except ValueError:
            fixed[k] = v
    spec = DesignSpec(drug=args.drug, objective=args.objective, maximize=not args.minimize,
                      constraints=dict(_parse_constraint(c) for c in (args.constraint or [])), fixed=fixed)
    res = suggest_formulations(pred, df, spec, n_suggest=args.n, n_candidates=args.candidates, seed=args.seed)
    out = cfg.path("models") / "design_suggestions.csv"
    res.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    cols = ["polymer", "surfactant", "method", "organic_solvent", "polymer_mw_kda", "drug_polymer_ratio",
            f"pred_{spec.objective}", f"lo_{spec.objective}", f"hi_{spec.objective}",
            *[f"pred_{c}" for c in spec.constraints], "p_constraints", "acquisition", "outside_data"]
    print(res[[c for c in cols if c in res]].round(3).to_string(index=False))
    print(f"\nBest {spec.objective} observed for {spec.drug} under these constraints: {res['best_observed'].iloc[0]:.3g}"
          if len(res) else "No candidates.")
    print(f"Full table: {out}. Suggestions flagged outside_data are extrapolations: test them, but trust them less.")


def cmd_llm_check(cfg, args):
    import time

    from .llm.clients import LLMError, chat_json
    from .llm.roles import ROLE_DESCRIPTIONS, ROLES, build_role
    schema = {"type": "object", "properties": {"size_nm": {"type": ["number", "null"]}},
              "required": ["size_nm"], "additionalProperties": False}
    ok = True
    for role in ROLES:
        try:
            client = build_role(cfg, role)
        except ValueError as exc:
            print(f"[FAIL] {role:<9} {exc}")
            ok = False
            continue
        t0 = time.time()
        try:
            res = chat_json(client, "Answer with JSON only.",
                            'Text: "The nanoparticles had a mean size of 152.3 nm." Extract size_nm.', schema)
            good = isinstance(res, dict) and abs(float(res.get("size_nm") or 0) - 152.3) < 0.01
            print(f"[{' OK ' if good else 'WARN'}] {role:<9} {client.name:<32} {time.time() - t0:5.1f}s  "
                  f"{json.dumps(res)}  ({ROLE_DESCRIPTIONS[role]})")
        except LLMError as exc:
            ok = False
            print(f"[FAIL] {role:<9} {client.name:<32} {exc}")
    if not ok:
        sys.exit("Some models are not reachable. With Ollama: start it (ollama serve) and pull the models "
                 "named in configs/default.yaml under llm.roles.")


def cmd_demo(cfg, args):
    """End-to-end run on SYNTHETIC data written under data/ (clearly labelled as synthetic)."""
    from .synthetic import make_synthetic_formulations, make_synthetic_papers
    df = make_synthetic_formulations(args.n)
    out = _formulations_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    for p in make_synthetic_papers(df):
        write_json(p.to_dict(), cfg.path("extracted_text") / f"{p.paper_id}.json")
    log.warning("DEMO MODE: wrote SYNTHETIC formulations to %s", out)
    ns = argparse.Namespace
    cmd_build_graph(cfg, ns(input=None, neo4j=False))
    cmd_embed_kge(cfg, ns(method="spectral", dim=64))
    cmd_embed_chem(cfg, ns(input=None, backend="hashed" if args.offline else "auto"))
    cmd_train(cfg, ns(input=None, models="random_forest,lightgbm,xgboost,mlp", ablation=True, group_col=None))
    if has_module("torch_geometric"):
        cmd_gnn(cfg, ns(archs=None, drug="Curcumin"))
    cmd_ask(cfg, ns(question="Which polymers give the highest encapsulation efficiency for curcumin?",
                    no_llm=args.offline))
    cmd_design(cfg, ns(drug="Curcumin", objective="ee_pct", minimize=False, constraint=["size_nm:100:200", "pdi::0.25"],
                       fix=None, n=8, candidates=1500, seed=0, input=None))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nanoformkg", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML overriding configs/default.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("collect"); s.add_argument("--query"); s.add_argument("--max-results", type=int)
    s = sub.add_parser("ingest"); s.add_argument("--input", help="folder of PDFs and/or JATS XML files")
    s = sub.add_parser("extract"); s.add_argument("--backends", help="comma list: rules,scispacy,transformer,llm"); s.add_argument("--refresh-llm", action="store_true", help="ignore cached LLM results and call the API again")
    s = sub.add_parser("annotate", help="write a gold-set template to correct by hand"); s.add_argument("--input"); s.add_argument("--n", type=int, default=30); s.add_argument("--seed", type=int, default=0); s.add_argument("--out")
    s = sub.add_parser("eval-extraction", help="score extraction against a hand-corrected gold set"); s.add_argument("--gold"); s.add_argument("--pred"); s.add_argument("--rel-tol", type=float, default=0.05)
    s = sub.add_parser("build-graph"); s.add_argument("--input"); s.add_argument("--neo4j", action="store_true")
    s = sub.add_parser("embed-kge"); s.add_argument("--method", choices=["spectral", "node2vec", "pykeen"], default="spectral"); s.add_argument("--dim", type=int, default=64)
    s = sub.add_parser("embed-chem"); s.add_argument("--input"); s.add_argument("--backend", choices=["auto", "chemberta", "morgan", "hashed"], default="auto")
    s = sub.add_parser("train"); s.add_argument("--input"); s.add_argument("--models"); s.add_argument("--ablation", action="store_true"); s.add_argument("--group-col", default=None, help="e.g. paper_id for GroupKFold")
    s = sub.add_parser("gnn"); s.add_argument("--archs"); s.add_argument("--drug")
    s = sub.add_parser("ask"); s.add_argument("question"); s.add_argument("--no-llm", action="store_true")
    s = sub.add_parser("design", help="suggest next formulations to try"); s.add_argument("--drug", required=True); s.add_argument("--objective", default="ee_pct"); s.add_argument("--minimize", action="store_true"); s.add_argument("--constraint", action="append", help="target:min:max, repeatable, e.g. size_nm:100:200 or pdi::0.2"); s.add_argument("--fix", action="append", help="column=value to hold fixed, e.g. method=Nanoprecipitation"); s.add_argument("--n", type=int, default=10); s.add_argument("--candidates", type=int, default=2000); s.add_argument("--seed", type=int, default=0); s.add_argument("--input")
    sub.add_parser("llm-check", help="test the extractor / grounder / judge model servers")
    s = sub.add_parser("demo"); s.add_argument("--n", type=int, default=400); s.add_argument("--offline", action="store_true", help="no model downloads / API calls")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    {"collect": cmd_collect, "ingest": cmd_ingest, "extract": cmd_extract, "annotate": cmd_annotate,
     "eval-extraction": cmd_eval_extraction, "build-graph": cmd_build_graph,
     "embed-kge": cmd_embed_kge, "embed-chem": cmd_embed_chem, "train": cmd_train, "gnn": cmd_gnn,
     "ask": cmd_ask, "design": cmd_design, "llm-check": cmd_llm_check, "demo": cmd_demo}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
