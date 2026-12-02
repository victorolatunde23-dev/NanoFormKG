import json

from nanoformkg.ner.lexicon import normalize
from nanoformkg.ner.llm_extractor import LLMExtractor, parse_json_response
from nanoformkg.ner.pipeline import NERPipeline
from nanoformkg.ner.rule_ner import RuleBasedNER, extract_property_values
from nanoformkg.ner.transformer_ner import silver_bio_tags
from nanoformkg.schema import Paper

from .conftest import SAMPLE_TEXT


def test_rule_ner_entities():
    ents = RuleBasedNER().extract(SAMPLE_TEXT)
    found = {(e.label, e.normalized) for e in ents}
    assert ("DRUG", "Curcumin") in found
    assert ("POLYMER", "PLGA") in found
    assert ("SURFACTANT", "PVA") in found
    assert ("METHOD", "Nanoprecipitation") in found
    assert ("PROPERTY", "Zeta Potential") in found


def test_longest_match_and_case_sensitivity():
    ents = RuleBasedNER().extract("PLGA-PEG nanoparticles; the cs group (lowercase) is ambiguous")
    labels = [(e.label, e.normalized) for e in ents]
    assert ("POLYMER", "PLGA-PEG") in labels
    assert ("POLYMER", "PLGA") not in labels
    assert ("POLYMER", "Chitosan") not in labels  # lowercase "cs" is ambiguous; only "CS" counts


def test_property_values():
    v = extract_property_values(SAMPLE_TEXT)
    assert v["size_nm"][0] == 152.3
    assert v["pdi"][0] == 0.12
    assert v["zeta_mv"][0] == -23.5
    assert v["ee_pct"][0] == 85.4
    assert v["drug_loading_pct"][0] == 7.8
    assert v["sonication_time_min"][0] == 2
    assert v["temperature_c"][0] == 25
    assert v["mixing_rate_rpm"][0] == 500


def test_micrometre_conversion():
    assert extract_property_values("particle size of 1.2 µm")["size_nm"][0] == 1200


def test_normalize():
    assert normalize("poly(lactic-co-glycolic acid)", "POLYMER") == "PLGA"
    assert normalize("Pluronic F68") == "Poloxamer 188"
    assert normalize("n/a") is None


def test_pipeline_text_formulation():
    paper = Paper("p1", title="Curcumin PLGA NPs", abstract=SAMPLE_TEXT)
    res = NERPipeline(["rules"]).process_paper(paper)
    f = res["formulations"][0]
    assert f["drug"] == "Curcumin" and f["polymer"] == "PLGA" and f["method"] == "Nanoprecipitation"
    assert f["size_nm"] == 152.3 and f["ee_pct"] == 85.4


def test_llm_extractor_with_stub():
    payload = {"formulations": [{"Drug": "curcumin", "Polymer": "poly(lactide-co-glycolide)", "Surfactant": "PVA",
                                 "Method": "nanoprecipitation", "DrugConc": 5, "PolymerConc": 50, "Size": 150,
                                 "PDI": 0.1, "Zeta": -20, "EE": 80}]}
    seen = {}

    def fake(prompt):
        seen["prompt"] = prompt
        return "```json\n" + json.dumps(payload) + "\n```"

    forms = LLMExtractor(complete_fn=fake).extract(SAMPLE_TEXT, paper_id="p1")
    assert "Return JSON only." in seen["prompt"]
    f = forms[0]
    assert (f.drug, f.polymer, f.method) == ("Curcumin", "PLGA", "Nanoprecipitation")
    assert (f.size_nm, f.pdi, f.zeta_mv, f.ee_pct, f.drug_conc_mg) == (150, 0.1, -20, 80, 5)
    assert f.source == "llm"


def test_llm_pipeline_falls_back_on_error():
    def broken(prompt):
        raise RuntimeError("no network")
    res = NERPipeline(["rules", "llm"], llm_complete_fn=broken).process_paper(Paper("p", abstract=SAMPLE_TEXT))
    assert res["formulations"][0]["source"] == "text"


def test_parse_json_with_prose():
    assert parse_json_response('Here you go: {"formulations": []}') == {"formulations": []}


def test_silver_tags():
    tags = dict(silver_bio_tags("Curcumin loaded PLGA nanoparticles"))
    assert tags["Curcumin"] == "B-DRUG" and tags["PLGA"] == "B-POLYMER"


def test_llm_sees_tables_and_cache_is_used():
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return json.dumps({"formulations": [{"drug": "Curcumin", "polymer": "PLGA", "surfactant": None,
                                             "method": None, "drug_conc_mg": None, "polymer_conc_mg": None,
                                             "size_nm": 150, "pdi": None, "zeta_mv": None, "ee_pct": 80}]})

    ner = NERPipeline(["rules", "llm"], llm_complete_fn=fake)
    cache: dict = {}
    paper = Paper("p1", title="t", abstract="a", full_text="body " * 10)
    res = ner.process_paper(paper, tables_text="Table 1\nCode,Size\nF1,150", llm_cache=cache)
    assert "TABLES:\nTable 1" in calls[0] and calls[0].index("TABLES") < calls[0].index("body")
    assert res["formulations"][0]["source"] == "llm" and "p1" in cache
    res2 = ner.process_paper(paper, tables_text="", llm_cache=cache)
    assert len(calls) == 1 and res2["formulations"][0]["ee_pct"] == 80


def test_merge_prefers_llm_then_tables():
    import pandas as pd
    from nanoformkg.cli import merge_extractions
    tables = pd.DataFrame([{"formulation_id": "A_t0_1", "paper_id": "A", "size_nm": 1.0, "source": "table"},
                           {"formulation_id": "B_t0_1", "paper_id": "B", "size_nm": 2.0, "source": "table"}])
    texts = pd.DataFrame([{"formulation_id": "A_llm_0", "paper_id": "A", "size_nm": 3.0, "source": "llm"},
                          {"formulation_id": "B_text_0", "paper_id": "B", "size_nm": 4.0, "source": "text"},
                          {"formulation_id": "C_text_0", "paper_id": "C", "size_nm": 5.0, "source": "text"}])
    m = merge_extractions(tables, texts)
    assert sorted(m.formulation_id) == ["A_llm_0", "B_t0_1", "C_text_0"]


def test_llm_auth_error_stops_pipeline():
    import pytest

    class AuthErr(Exception):
        status_code = 401

    def fake(prompt):
        raise AuthErr("Invalid bearer token")

    with pytest.raises(AuthErr):
        NERPipeline(["rules", "llm"], llm_complete_fn=fake).process_paper(Paper("p", abstract=SAMPLE_TEXT))


def test_llm_credit_error_stops_pipeline():
    import pytest

    class CreditErr(Exception):
        status_code = 400

    def fake(prompt):
        raise CreditErr("Your credit balance is too low to access the Anthropic API.")

    with pytest.raises(CreditErr):
        NERPipeline(["rules", "llm"], llm_complete_fn=fake).process_paper(Paper("p", abstract=SAMPLE_TEXT))
