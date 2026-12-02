# NanoFormKG

**A knowledge graph-enhanced platform for nanoparticle formulation discovery.**

NanoFormKG mines nanoparticle formulation papers, builds a knowledge graph of drugs, polymers,
surfactants, methods and measured outcomes, learns graph and chemical embeddings, predicts
**particle size, PDI, zeta potential and encapsulation efficiency**, and answers formulation
questions with Graph-RAG.

```
Literature collection -> PDF parsing -> NER + information extraction -> Knowledge graph
      -> KG embeddings -> Prediction models -> Graph-RAG -> Streamlit dashboard
```

## Quick start

```bash
pip install -e ".[dev]"                 # core: numpy, pandas, scikit-learn, networkx, scipy
nanoformkg demo --offline               # runs every stage on SYNTHETIC data, no downloads / API calls
streamlit run app/streamlit_app.py      # needs: pip install -e ".[app]"
pytest -q
```

Heavy dependencies are optional extras, imported only when a stage needs them:

| Extra | Enables |
|---|---|
| `pdf` | PyMuPDF, pdfplumber, camelot, tabula-py |
| `ner` | SciSpacy, BioBERT / PubMedBERT (transformers) |
| `llm` | LLM extraction with Claude (Anthropic SDK) |
| `graph` | Neo4j export, PyVis |
| `kge` | PyKEEN (TransE, RotatE, ComplEx), node2vec |
| `chem` | ChemBERTa, PubChem lookup, RDKit fingerprints |
| `ml` | XGBoost, LightGBM, PyTorch (Transformer regressor) |
| `gnn` | PyTorch Geometric (GraphSAGE, GAT, GCN) |
| `rag` | SentenceTransformers (bge / e5), FAISS, ChromaDB |
| `tabpfn` | TabPFN small-data foundation model (weights need a Hugging Face login, see below) |
| `descriptors` | RDKit, for drug logP |
| `app` | Streamlit dashboard |
| `all` | everything |

## Real-data pipeline

```bash
nanoformkg collect --max-results 100      # Europe PMC open-access search + full-text XML -> data/raw_pdfs
nanoformkg ingest                          # PDFs and/or XML -> data/extracted_text, tables -> data/extracted_tables
nanoformkg extract --backends rules,llm    # NER + LLM + table normalisation -> data/entities/formulations.csv
nanoformkg build-graph [--neo4j]           # data/graph/kg.json, kg.cypher (+ Neo4j)
nanoformkg embed-kge --method pykeen       # TransE/RotatE/ComplEx x 128/256/512 comparison
nanoformkg embed-kge --method node2vec     # or spectral (default, no deps); saved to data/embeddings/kge.pkl
nanoformkg embed-chem                      # ChemBERTa 768-d -> drug_embeddings.pkl, excipient_embeddings.pkl
nanoformkg train --ablation --group-col paper_id   # 5-fold CV, MAE/RMSE/R², feature ablations
nanoformkg gnn --drug Curcumin             # GraphSAGE / GAT / GCN link prediction + polymer ranking by EE
nanoformkg ask "Which polymers give the highest EE for curcumin?"
nanoformkg design --drug Curcumin --objective ee_pct --constraint size_nm:100:200 --constraint pdi::0.2
```

### Checking extraction quality

```bash
nanoformkg annotate --n 30        # data/gold/gold_template.csv: 30 random papers' extracted rows
# correct it by hand against the papers (fix values, fill blanks, delete wrong rows, add missed ones),
# save as data/gold/gold.csv, then:
nanoformkg eval-extraction        # precision / recall / F1 per field -> data/gold/extraction_scores.csv
```

Each LLM row also carries `evidence` (the verbatim sentence the values came from) and is checked
automatically: `verified` is true only when every number and the quote are found in the paper's
text; otherwise `verification_notes` says what was missing. Review unverified rows first.

**Re-extraction cost.** The extraction prompt changed (new fields + evidence), so cached LLM results
from the earlier prompt are not reused: `extract --backends rules,llm` calls the API again for every
paper. Run it on a subset first if credit is limited.

### Design: what to try next

`design` generates candidate formulations around real ones for the chosen drug (components swapped
only within the same preparation method, process variables varied within observed ranges), predicts
every property with uncertainty, and ranks them by expected improvement on the objective times the
probability that all constraints hold. Output: `models/design_suggestions.csv`, with `novelty`,
`outside_data` (extrapolation) and `nearest_known` columns. `--fix method=Nanoprecipitation` holds a
variable fixed. Suggestions are hypotheses to test, then add the results and retrain.

### TabPFN

`pip install -e ".[tabpfn]"`, accept the model licence on its Hugging Face page, then
`hf auth login` (or set `HF_TOKEN`). Without access, `train` skips TabPFN with a warning.

Settings live in [`configs/default.yaml`](configs/default.yaml); pass `--config my.yaml` to override.
LLM stages use `claude-opus-5-5` and read `ANTHROPIC_API_KEY`; without it they fall back to
rules-only extraction and evidence-only answers. Neo4j reads `NEO4J_PASSWORD`.

## Layout

```
NanoFormKG/
├── data/            raw_pdfs/ extracted_text/ extracted_tables/ entities/ graph/ embeddings/
├── src/             (installed as the `nanoformkg` package)
│   ├── ingestion/   Stage 1  load_pdf, extract_text, extract_tables, Europe PMC collector
│   ├── ner/         Stage 2  lexicon + regex NER, SciSpacy, BioBERT/PubMedBERT, LLM JSON extraction
│   ├── extraction/  Stage 3  table header mapping, unit parsing, validation rules
│   ├── graph/       Stage 4  NetworkX KG, Neo4j/Cypher export, queries, PyVis
│   ├── kge/         Stage 5  PyKEEN models, Node2Vec, spectral baseline, EmbeddingStore
│   ├── chemistry/   Stage 6  name -> SMILES -> ChemBERTa embeddings
│   ├── prediction/  Stages 7-8  fusion features, RF/XGB/LGBM/MLP/Transformer, 5-fold CV
│   ├── gnn/         Stage 9  GraphSAGE/GAT/GCN link prediction + EE head
│   ├── rag/         Stage 10 Graph-RAG (KG + vector retrieval + LLM)
│   ├── foundation/  Stage 11 Masked Formulation Modeling (skeleton, future work)
│   ├── design/      Bayesian-optimisation formulation suggestions
│   ├── evaluation/  metrics (regression, extraction P/R/F1 vs gold set, ranking)
│   ├── synthetic.py SYNTHETIC demo data generator
│   └── cli.py       `nanoformkg` command
├── app/             Stage 12 Streamlit dashboard
├── configs/  notebooks/  models/  tests/
```

## Stage notes

**1. Ingestion.** `collect` downloads open-access full texts as JATS XML from Europe PMC's REST
API (its website PDF links refuse scripts); tables in XML are already structured and their captions
are kept as context. You can also drop your own PDFs into `data/raw_pdfs`. For PDFs: PyMuPDF for text (pdfplumber fallback); tables from pdfplumber, camelot and
tabula in the configured order (the first backend that finds tables wins, to avoid duplicates).
Each paper is stored as `{"paper_id", "title", "abstract", "full_text", ...}`.

**2. NER.** The rule-based NER (curated lexicons in `src/ner/lexicon.py` + regexes for size, PDI,
zeta, EE, drug loading, sonication time, pH, temperature, mixing rate) always runs. SciSpacy and
transformer NER are pluggable; base BioBERT/PubMedBERT checkpoints need fine-tuning on formulation
labels first (`silver_bio_tags` produces silver BIO data from the rule NER). The LLM extractor
sends the spec's prompt ("... Return JSON only.") with a JSON schema constraint, so responses always
parse.

**3. Tables.** Headers are mapped to `Drug, Polymer, Surfactant, Method, DrugConc, PolymerConc, Size,
PDI, Zeta, EE`; values such as `152.3 ± 4.1 nm` or `1.2 µm` are parsed; components missing from the
table are filled from row text or the paper's title/abstract. Validation: `Size > 0`, `0 <= PDI <= 1`,
`-100 < Zeta < 100`, `0 < EE <= 100`. Invalid cells are blanked and logged in
`validation_report.csv`.

**4. Knowledge graph.** Node types `Drug, Polymer, Surfactant, Method, Formulation, Property, Paper`;
relations `CONTAINS_DRUG, USES_POLYMER, USES_SURFACTANT, PREPARED_BY, ACHIEVES_SIZE, ACHIEVES_PDI,
ACHIEVES_ZETA, ACHIEVES_EE, REPORTED_IN`, plus `LOADED_IN` (Drug -> Formulation) so the spec's
`MATCH (d:Drug)-[:LOADED_IN]->(f) RETURN f` works. Outcomes become binned Property nodes
(e.g. `EE:85-100%`) with the exact value on the edge.

**5. KG embeddings.** `compare_models` trains TransE/RotatE/ComplEx at 128/256/512 dims and reports
MRR and Hits@k. Embeddings are stored with `drug_vector`, `polymer_vector` and `formulation_vector`
views. **Leakage guard:** embeddings that feed property prediction are trained on
`without_relations(g)`, which drops the `ACHIEVES_*` edges; otherwise test-fold outcomes leak into
the features.

**6. Chemical embeddings.** Name -> SMILES via a local table, cache and PubChem; ChemBERTa
(`seyonec/ChemBERTa-zinc-base-v1`, mean-pooled, 768-d). Polymers use representative repeat units.
Morgan fingerprints and a hashed n-gram embedding are available offline. Verify the local SMILES
table against PubChem before publishing.

**7-8. Fusion and prediction.** `X = concat([chemberta, kge, experimental_features])` (chemical
blocks PCA-reduced by default). RandomForest, XGBoost, LightGBM, MLP and a tabular Transformer
encoder, evaluated with `KFold(n_splits=5)` (or `GroupKFold` by paper with `--group-col paper_id`,
which is the honest setting for literature data). Features are re-fitted inside each fold.
`--ablation` compares fusion against experimental-only, chem+exp and kge+exp.
Experimental features include polymer MW, LA:GA ratio, end group, organic solvent, drug:polymer and
organic:aqueous ratios and drug logP (RDKit, or PubChem XLogP when `chemistry.use_pubchem` is on).
Size is modelled on a log scale. A multi-task MLP (all four properties at once) and TabPFN are also
benchmarked. Every model reports a 90% split-conformal interval (`pi90_coverage` should be near 0.90;
`pi90_halfwidth` is its typical ±), and the saved predictor returns `lo_`/`hi_` bounds and an
ensemble `std_` for each property.

**9. GNNs.** GraphSAGE, GAT and GCN encoders with learnable node embeddings. The link head predicts
held-out formulation-component edges (AUC/AP against same-type negatives). The EE head predicts the
expected EE for any Drug-Polymer pair, including unseen pairs (`predict_ee`, `rank_polymers`).
`ACHIEVES_EE` edges are hidden from message passing.

**10. Graph-RAG.** Question -> entity linking -> KG facts and matching formulations -> vector
retrieval over paper chunks (FAISS, ChromaDB or NumPy; bge/e5 or TF-IDF) -> Claude answer with
paper citations. Without an LLM it returns the evidence.

**11. Foundation model (future work).** Formulation tokenizer (`[Doxorubicin] [PLGA] [PVA]
[Nanoprecipitation] [DrugConc=5-10mg] ...`), BERT-style masking and a minimal Masked Formulation
Modeling loop. It is a starting point to scale once enough real formulations are extracted.

**12. Dashboard.** A dark "lab terminal" theme (run Streamlit from the repo root so
`.streamlit/config.toml` applies). Tabs: Ingest (upload a PDF), Dataset (filters and charts),
Extraction QA (verified share, flagged rows, evidence inspector, validation report, gold-set scores),
Graph (PyVis ego graph), Query (Graph-RAG chat), Predict (all inputs, 90% intervals, nearest known
formulations), Design (Bayesian-optimisation suggestions) and Models (CV benchmark, calibration,
ablation).

## About the synthetic data

`nanoformkg demo` and the tests use `src/synthetic.py`, which generates formulations with built-in
relationships (e.g. hydrophobic drugs encapsulate better in PLGA/PCL). It exists to exercise the
code. Numbers produced on it say nothing about real nanoparticles; never report them as results.
The dashboard shows a warning whenever synthetic rows are loaded.
