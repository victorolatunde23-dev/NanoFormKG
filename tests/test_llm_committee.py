import json

import pytest
from nanoformkg.llm import clients as C
from nanoformkg.llm.committee import ExtractionCommittee, check_grounding
from nanoformkg.ner.llm_extractor import LLMExtractor

PAPER = ("Curcumin-loaded PLGA nanoparticles were prepared by nanoprecipitation. "
         "The optimised formulation had a mean size of 152.3 nm, a PDI of 0.11 and an encapsulation "
         "efficiency of 84.2%. Blank nanoparticles measured 140 nm.")

EXTRACTED = {"formulations": [
    {"drug": "curcumin", "polymer": "PLGA", "surfactant": None, "method": "nanoprecipitation",
     "organic_solvent": None, "polymer_end_group": None, "drug_conc_mg": None, "polymer_conc_mg": None,
     "polymer_mw_kda": None, "la_pct": None, "drug_polymer_ratio": None, "organic_aqueous_ratio": None,
     "size_nm": 152.3, "pdi": 0.11, "zeta_mv": -25.0, "ee_pct": 48.2,
     "evidence": "The optimised formulation had a mean size of 152.3 nm"},
    {"drug": None, "polymer": "PLGA", "surfactant": None, "method": None, "organic_solvent": None,
     "polymer_end_group": None, "drug_conc_mg": None, "polymer_conc_mg": None, "polymer_mw_kda": None,
     "la_pct": None, "drug_polymer_ratio": None, "organic_aqueous_ratio": None,
     "size_nm": 140.0, "pdi": None, "zeta_mv": None, "ee_pct": None,
     "evidence": "Blank nanoparticles measured 140 nm."},
]}

GROUNDING = {"formulations": [
    {"index": 0, "is_formulation": True, "facts": [
        {"field": "drug", "status": "supported", "quote": "Curcumin-loaded PLGA nanoparticles", "paper_value": None},
        {"field": "polymer", "status": "supported", "quote": "Curcumin-loaded PLGA nanoparticles", "paper_value": None},
        {"field": "method", "status": "supported", "quote": "prepared by nanoprecipitation", "paper_value": None},
        {"field": "size_nm", "status": "supported", "quote": "a mean size of 152.3 nm", "paper_value": None},
        {"field": "pdi", "status": "supported", "quote": "a PDI of 0.11", "paper_value": None},
        # hallucinated support: the quote is not in the paper -> must be downgraded in code
        {"field": "zeta_mv", "status": "supported", "quote": "zeta potential of -25 mV", "paper_value": None},
        {"field": "ee_pct", "status": "contradicted", "quote": "encapsulation efficiency of 84.2%",
         "paper_value": 84.2}]},
    {"index": 1, "is_formulation": False, "facts": [
        {"field": "size_nm", "status": "supported", "quote": "Blank nanoparticles measured 140 nm", "paper_value": None}]},
]}

JUDGE = {"decisions": [
    {"index": 0, "decision": "revise", "corrections": [{"field": "ee_pct", "value": 84.2},
                                                       {"field": "size_nm", "value": 999}],  # not from audit
     "drop_fields": ["zeta_mv"], "rationale": "EE misread; zeta not reported."},
    {"index": 1, "decision": "reject", "corrections": [], "drop_fields": [], "rationale": "Blank particles."},
]}


class Fake:
    def __init__(self, name, reply):
        self.name, self.reply, self.prompts = name, reply, []

    def chat(self, system, prompt, schema=None):
        self.prompts.append(prompt)
        return self.reply if isinstance(self.reply, str) else json.dumps(self.reply)


def committee(grounding=GROUNDING, judge=JUDGE):
    ext = LLMExtractor(Fake("extractor", EXTRACTED))
    return ExtractionCommittee(ext, Fake("grounder", grounding), Fake("judge", judge) if judge else None)


def test_committee_accepts_revises_and_rejects():
    final, audit = committee().extract(PAPER, paper_id="p1", tables_text="")
    assert len(final) == 1 and len(audit) == 2
    f = final[0]
    assert f.judge_decision == "revise"
    assert f.ee_pct == 84.2           # correction backed by a verbatim quote is applied
    assert f.size_nm == 152.3         # correction not found by the auditor is ignored
    assert f.zeta_mv is None          # unsupported field dropped
    assert f.verified is True         # remaining numbers are all in the paper
    assert "zeta_mv:unsupported" in f.grounding_flags
    assert audit[1]["decision"] == "reject"


def test_grounder_quotes_are_checked_in_code():
    cands = LLMExtractor(Fake("x", EXTRACTED)).extract(PAPER, "p1")
    facts = {fa["field"]: fa for fa in check_grounding(GROUNDING, cands, PAPER)[0]}
    assert facts["size_nm"]["status"] == "supported"
    assert facts["zeta_mv"]["status"] == "unsupported"
    assert facts["zeta_mv"]["note"] == "auditor quote not found in paper"
    # a real quote that does not contain the claimed value does not count as support
    bad = {"formulations": [{"index": 0, "is_formulation": True, "facts": [
        {"field": "pdi", "status": "supported", "quote": "a mean size of 152.3 nm", "paper_value": None}]}]}
    facts = {fa["field"]: fa for fa in check_grounding(bad, cands, PAPER)[0]}
    assert facts["pdi"]["status"] == "unsupported"


def test_grounder_failure_keeps_rows_unjudged():
    final, audit = committee(grounding="not json at all").extract(PAPER, paper_id="p1")
    assert len(final) == 2 and all(f.judge_decision == "unjudged" for f in final) and audit == []


def test_judge_failure_keeps_grounded_rows():
    final, _ = committee(judge="garbage").extract(PAPER, paper_id="p1")
    assert len(final) == 2 and all(f.judge_decision == "unjudged" for f in final)
    assert final[0].grounding_flags


def test_extractor_only_committee():
    final, audit = ExtractionCommittee(LLMExtractor(Fake("x", EXTRACTED))).extract(PAPER, "p1")
    assert len(final) == 2 and audit == []


def test_strip_reasoning_and_parse():
    assert C.parse_json_response('<think>hmm {"a": 2}</think>\n{"a": 1}') == {"a": 1}
    assert C.parse_json_response('reasoning...</think>```json\n{"a": 1}\n```') == {"a": 1}


def test_chat_json_retries_once():
    replies = iter(["sorry", '{"ok": true}'])

    class Flaky:
        name = "flaky"

        def chat(self, system, prompt, schema=None):
            return next(replies)

    assert C.chat_json(Flaky(), "s", "p", None) == {"ok": True}


class Resp:
    def __init__(self, status, data):
        self.status_code, self._data, self.text = status, data, json.dumps(data)

    def json(self):
        return self._data


def test_ollama_payload(monkeypatch):
    seen = {}

    def post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, payload=json)
        return Resp(200, {"message": {"content": '<think>x</think>{"size_nm": 152.3}'}})

    monkeypatch.setattr(C.requests, "post", post)
    client = C.make_client({"provider": "ollama", "model": "qwen3:30b", "think": False, "num_ctx": 32768})
    out = client.chat("sys", "prompt", {"type": "object"})
    assert out == '{"size_nm": 152.3}'
    assert seen["url"].endswith("/api/chat")
    assert seen["payload"]["format"] == {"type": "object"}
    assert seen["payload"]["options"]["num_ctx"] == 32768 and seen["payload"]["think"] is False


def test_openai_compatible_payload(monkeypatch):
    seen = {}

    def post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, payload=json, headers=headers)
        return Resp(200, {"choices": [{"message": {"content": '{"a": 1}'}}]})

    monkeypatch.setattr(C.requests, "post", post)
    monkeypatch.setenv("MY_KEY", "secret")
    client = C.make_client({"provider": "openai", "model": "openai/gpt-oss-20b",
                            "base_url": "http://gpu:8000/v1", "api_key_env": "MY_KEY", "reasoning_effort": "high"})
    assert client.chat("s", "p", {"type": "object"}) == '{"a": 1}'
    assert seen["url"] == "http://gpu:8000/v1/chat/completions"
    assert seen["payload"]["response_format"]["type"] == "json_schema"
    assert seen["payload"]["reasoning_effort"] == "high"
    assert seen["headers"]["Authorization"] == "Bearer secret"


def test_server_down_and_missing_model_are_fatal(monkeypatch):
    def down(*a, **k):
        raise C.requests.ConnectionError("refused")

    monkeypatch.setattr(C.requests, "post", down)
    with pytest.raises(C.LLMFatalError, match="Is the server running"):
        C.OllamaClient("qwen3:30b").chat("s", "p")
    monkeypatch.setattr(C.requests, "post", lambda *a, **k: Resp(404, {"error": "model 'x' not found"}))
    with pytest.raises(C.LLMFatalError, match="ollama pull qwen3:30b"):
        C.OllamaClient("qwen3:30b").chat("s", "p")


def test_pipeline_stops_on_fatal_error():
    from nanoformkg.ner.pipeline import NERPipeline
    from nanoformkg.schema import Paper

    def down(prompt):
        raise C.LLMFatalError("Cannot reach Ollama")

    with pytest.raises(C.LLMFatalError):
        NERPipeline(["rules", "llm"], llm_complete_fn=down).process_paper(Paper("p", abstract=PAPER))


def test_roles_from_default_config():
    from nanoformkg.config import load_config
    from nanoformkg.llm.roles import build_committee, build_roles
    cfg = load_config()
    roles = build_roles(cfg)
    assert {r: type(c).__name__ for r, c in roles.items()} == {
        "extractor": "OllamaClient", "grounder": "OllamaClient", "judge": "OllamaClient"}
    assert len({c.model for c in roles.values()}) == 3   # three different models
    com = build_committee(cfg)
    assert com.grounder is not None and com.judge is not None
    assert set(com.models) == {"extractor", "grounder", "judge"}


def test_rag_answer_is_checked():
    import pandas as pd
    from nanoformkg.graph.builder import KnowledgeGraphBuilder
    from nanoformkg.rag.graphrag import GraphRAG
    df = pd.DataFrame([{"formulation_id": "f1", "paper_id": "p1", "drug": "Curcumin", "polymer": "PLGA",
                        "ee_pct": 84.2, "source": "llm"}])
    g = KnowledgeGraphBuilder().add_formulations(df).build()
    checker = Fake("grounder", {"claims": [{"claim": "PLGA gives 84% EE", "supported": True, "quote": "84.2"},
                                           {"claim": "PCL gives 99% EE", "supported": False, "quote": None}]})
    rag = GraphRAG(g, llm=lambda s, p: "PLGA gives 84% EE [p1]. PCL gives 99% EE.", checker=checker)
    rag.index_documents([{"paper_id": "p1", "text": "Curcumin PLGA nanoparticles reached 84.2% EE."}])
    ans = rag.ask("Which polymer gives the best EE for curcumin?")
    assert "Not supported by the retrieved evidence" in ans.answer and "PCL gives 99% EE" in ans.answer
    assert len(ans.claims) == 2


def test_config_from_env(tmp_path, monkeypatch):
    from nanoformkg.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text("llm:\n  roles:\n    extractor:\n      model: qwen3:8b\n")
    monkeypatch.setenv("NFK_CONFIG", str(p))
    cfg = load_config()
    assert cfg.get("llm.roles.extractor.model") == "qwen3:8b"
    assert cfg.get("llm.roles.grounder.model") == "gemma3:27b"   # defaults kept


def test_colab_notebook_is_valid():
    import json
    from pathlib import Path
    nb = json.loads((Path(__file__).parent.parent / "notebooks" / "colab_open_weight_pipeline.ipynb").read_text())
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert nb["metadata"]["accelerator"] == "GPU"
    for needle in ("ollama pull", "llm-check", "extract --backends rules,llm", "GITHUB_TOKEN", "configs/colab.yaml"):
        assert needle in src
