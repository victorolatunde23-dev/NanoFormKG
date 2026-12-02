import pytest

from nanoformkg.evaluation.metrics import extraction_prf
from nanoformkg.foundation.tokenizer import FormulationTokenizer, mask_tokens
from nanoformkg.rag.graphrag import GraphRAG, chunk_text
from nanoformkg.synthetic import make_synthetic_papers
from nanoformkg.utils import has_module


@pytest.mark.optional
@pytest.mark.skipif(not has_module("torch_geometric"), reason="torch_geometric not installed")
@pytest.mark.parametrize("arch", ["graphsage", "gat", "gcn"])
def test_gnn_link_prediction(kg, arch):
    from nanoformkg.gnn.link_prediction import GNNLinkPredictor
    p = GNNLinkPredictor(arch=arch, epochs=30).fit(kg)
    assert 0 <= p.metrics["auc"] <= 1
    ee = p.predict_ee("Curcumin", "PLGA")
    assert 0 <= ee <= 100
    assert len(p.rank_polymers("Curcumin", 3)) == 3


def test_graphrag_offline(kg, synth_df):
    rag = GraphRAG(kg, top_k=3)
    n = rag.index_papers(make_synthetic_papers(synth_df))
    assert n > 0
    drug, poly = synth_df.dropna(subset=["drug", "polymer"]).iloc[0][["drug", "polymer"]]
    ans = rag.ask(f"What encapsulation efficiency does {drug.lower()} reach in {poly}?")
    assert f"Drug:{drug}" in ans.entities and f"Polymer:{poly}" in ans.entities
    assert len(ans.passages) == 3
    assert set(ans.table.drug) == {drug} and set(ans.table.polymer) == {poly}
    assert "no LLM configured" in ans.answer


def test_graphrag_with_stub_llm(kg):
    captured = {}

    def llm(system, prompt):
        captured["prompt"] = prompt
        return "answer"

    rag = GraphRAG(kg, llm=llm)
    rag.index_documents([{"paper_id": "X", "text": "Doxorubicin in chitosan nanoparticles."}])
    assert rag.ask("doxorubicin?").answer == "answer"
    assert "KNOWLEDGE GRAPH FACTS" in captured["prompt"] and "[X]" in captured["prompt"]


def test_chunk_text():
    chunks = chunk_text("a " * 2000, size=500, overlap=100)
    assert all(len(c) <= 500 for c in chunks) and len(chunks) > 1


def test_formulation_tokenizer(synth_df):
    tok = FormulationTokenizer().fit(synth_df)
    toks = tok.tokenize({"drug": "Doxorubicin", "polymer": "PLGA", "surfactant": "PVA",
                         "method": "Nanoprecipitation", "drug_conc_mg": 5, "polymer_conc_mg": 20})
    assert toks == ["[CLS]", "[Doxorubicin]", "[PLGA]", "[PVA]", "[Nanoprecipitation]",
                    "[DrugConc=5-10mg]", "[PolymerConc=20-50mg]", "[SEP]"]
    ids = tok.encode(synth_df.iloc[0].to_dict(), max_len=20)
    inp, lab = mask_tokens(ids, tok.vocab, prob=0.3, seed=0)
    assert len(inp) == 20 and any(l != -100 for l in lab)
    assert all(lab[i] == ids[i] for i in range(20) if lab[i] != -100)


@pytest.mark.optional
@pytest.mark.skipif(not has_module("torch"), reason="torch not installed")
def test_mfm_pretrain_runs(synth_df):
    from nanoformkg.foundation.model import pretrain
    _, _, losses = pretrain(synth_df.head(50), epochs=3)
    assert len(losses) == 3


def test_extraction_prf():
    gold = [{"drug": "Curcumin", "polymer": "PLGA", "size_nm": 150.0, "ee_pct": 80.0}]
    pred = [{"drug": "Curcumin", "polymer": "PLGA", "size_nm": 151.0, "ee_pct": 60.0}]
    r = extraction_prf(gold, pred, ["drug", "polymer", "size_nm", "ee_pct"])
    assert r["tp"] == 3 and r["fp"] == 1 and r["fn"] == 1
