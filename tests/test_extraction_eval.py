import pandas as pd
from nanoformkg.evaluation.extraction_eval import annotation_template, evaluate_extraction
from nanoformkg.ner.llm_extractor import verify_formulation
from nanoformkg.schema import Formulation


def test_evaluate_extraction_alignment():
    gold = pd.DataFrame([
        {"paper_id": "P1", "drug": "Curcumin", "polymer": "PLGA", "size_nm": 150.0, "ee_pct": 80.0},
        {"paper_id": "P1", "drug": "Curcumin", "polymer": "PCL", "size_nm": 210.0, "ee_pct": 70.0},
        {"paper_id": "P2", "drug": "Insulin", "polymer": "Chitosan", "size_nm": 300.0, "ee_pct": None},
    ])
    pred = pd.DataFrame([
        # P1 rows in reverse order, one wrong EE
        {"paper_id": "P1", "drug": "Curcumin", "polymer": "PCL", "size_nm": 211.0, "ee_pct": 70.0},
        {"paper_id": "P1", "drug": "Curcumin", "polymer": "PLGA", "size_nm": 150.0, "ee_pct": 60.0},
        {"paper_id": "P1", "drug": "Curcumin", "polymer": "PLA", "size_nm": None, "ee_pct": None},  # spurious? no: matches on drug
        {"paper_id": "P3", "drug": "X", "size_nm": 1.0},  # paper not in gold: ignored
    ])
    per_field, summary = evaluate_extraction(gold, pred, ["drug", "polymer", "size_nm", "ee_pct"])
    f = per_field.set_index("field")
    assert f.loc["size_nm", "tp"] == 2 and f.loc["size_nm", "fn"] == 1  # P2 missed entirely
    assert f.loc["ee_pct", "tp"] == 1 and f.loc["ee_pct", "fp"] == 1
    assert summary["rows_matched"] == 2 and summary["rows_missed"] == 1 and summary["rows_spurious"] == 1
    assert 0 < summary["precision"] < 1 and 0 < summary["recall"] < 1


def test_annotation_template_includes_empty_papers():
    pred = pd.DataFrame([{"formulation_id": "PMC1_llm_0", "paper_id": "PMC1", "drug": "Curcumin"}])
    t = annotation_template(pred, n_papers=2, all_paper_ids=["PMC1", "PMC2"])
    assert set(t.paper_id) == {"PMC1", "PMC2"}
    assert t.loc[t.paper_id == "PMC2", "drug"].isna().all()
    assert t.paper_link.iloc[0].startswith("https://europepmc.org/article/PMC/")


def test_verify_formulation():
    src = ("Curcumin-loaded PLGA (50:50, Mw 24,000 Da) nanoparticles had a mean size of 0.152 µm, PDI 0.12 "
           "and zeta potential of −23.5 mV. EE was 85.4%.")
    ok = Formulation("a", size_nm=152, pdi=0.12, zeta_mv=-23.5, ee_pct=85.4, la_pct=50,
                     evidence="a mean size of 0.152 µm, PDI 0.12 and zeta potential of −23.5 mV")
    assert verify_formulation(ok, src).verified is True
    bad = Formulation("b", size_nm=152, ee_pct=91.0, evidence="EE was 91% in the optimised batch with high loading")
    v = verify_formulation(bad, src)
    assert v.verified is False and "ee_pct=91" in v.verification_notes and "evidence" in v.verification_notes
