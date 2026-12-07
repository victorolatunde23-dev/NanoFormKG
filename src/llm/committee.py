"""Three-model extraction committee: main extractor -> evidence grounder -> judge.

1. **Extractor** (main LLM) reads the paper and proposes formulations as JSON, each with an evidence
   quote (``LLMExtractor``).
2. **Grounder** (evidence verifier) checks every extracted fact independently: it must quote the span
   of the paper that states it and mark the fact ``supported``, ``unsupported`` or ``contradicted``
   (giving the value the paper actually states). Its quotes are then checked *in code*: a quote that
   is not verbatim in the paper, or that does not contain the value, downgrades the fact to
   unsupported, so a hallucinating grounder cannot vouch for a hallucinated fact.
3. **Judge** sees the candidates, the grounding report, the deterministic checks and any rows parsed
   from the paper's tables, and makes the final decision per formulation: ``accept``, ``revise``
   (with corrections and fields to blank) or ``reject`` (not a real formulation, duplicate, blank
   control, mostly unsupported). Corrections are applied only when the grounder found the corrected
   value in the paper.

Using models from three different families keeps their errors less correlated. Each step degrades
gracefully: if the grounder or judge fails on a paper, the extractor's rows are kept and marked
``unjudged``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..schema import Formulation
from ..utils import get_logger
from .clients import ChatClient, LLMError, LLMFatalError, chat_json

log = get_logger(__name__)

FACT_FIELDS = ["drug", "polymer", "surfactant", "method", "organic_solvent", "polymer_end_group",
               "drug_conc_mg", "polymer_conc_mg", "polymer_mw_kda", "la_pct", "drug_polymer_ratio",
               "organic_aqueous_ratio", "size_nm", "pdi", "zeta_mv", "ee_pct"]
NUMERIC_FIELDS = {"drug_conc_mg", "polymer_conc_mg", "polymer_mw_kda", "la_pct", "drug_polymer_ratio",
                  "organic_aqueous_ratio", "size_nm", "pdi", "zeta_mv", "ee_pct"}

# --------------------------------------------------------------------------------------- grounder
GROUNDER_SYSTEM = ("You are an evidence auditor for scientific data extraction. You never trust the "
                   "extraction: every fact needs a verbatim quote from the paper. Answer with JSON only.")

GROUNDER_PROMPT = """Below are formulations another model extracted from a paper, and the paper itself.

For EVERY non-null field of EVERY formulation, find the span of the paper that states it.
- "quote": copy the shortest exact span (at most 200 characters) from the paper that states the value,
  character for character. Table rows count. Use null if no span states it.
- "status": "supported" if the quote states this value for this formulation; "contradicted" if the
  paper states a different value for this formulation; "unsupported" if the paper does not state it.
- "paper_value": when contradicted, the value the paper states (numbers as numbers, µm -> nm); else null.
Also set "is_formulation": false for rows that are not real drug-loaded formulations reported in this
paper (e.g. blank particles, values cited from other studies, duplicates of another row).

CANDIDATE FORMULATIONS (JSON):
{candidates}

PAPER TEXT:
<<<
{text}
>>>"""

_VAL = {"type": ["number", "string", "null"]}
GROUNDER_SCHEMA = {
    "type": "object",
    "properties": {"formulations": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "is_formulation": {"type": "boolean"},
            "facts": {"type": "array", "items": {
                "type": "object",
                "properties": {"field": {"type": "string"},
                               "status": {"type": "string", "enum": ["supported", "unsupported", "contradicted"]},
                               "quote": {"type": ["string", "null"]},
                               "paper_value": _VAL},
                "required": ["field", "status", "quote", "paper_value"], "additionalProperties": False}},
        },
        "required": ["index", "is_formulation", "facts"], "additionalProperties": False}}},
    "required": ["formulations"], "additionalProperties": False,
}

# --------------------------------------------------------------------------------------- judge
JUDGE_SYSTEM = ("You are the final reviewer of a scientific database. You weigh the extraction, the "
                "evidence audit and the automatic checks, and decide what enters the database. "
                "Answer with JSON only.")

JUDGE_PROMPT = """Decide which extracted formulations enter the database.

For each candidate (by index) choose:
- "accept": the row is a real formulation from this paper and its facts are supported.
- "revise": keep the row but fix it. In "corrections" give fields whose value should change to the
  value the evidence audit found in the paper (paper_value). In "drop_fields" list fields that are
  unsupported and should be blanked.
- "reject": not a real drug-loaded formulation from this paper, a duplicate, or its key results
  (size / EE) are unsupported or contradicted without a usable paper value.
Give a one-sentence "rationale". Do not invent values: corrections must come from the audit.

CANDIDATES (JSON):
{candidates}

EVIDENCE AUDIT (per fact: status, quote, paper_value):
{grounding}

AUTOMATIC CHECKS (numbers searched for in the paper text):
{checks}

THE PAPER'S TABLES (CSV with captions; may be empty):
{tables}"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"decisions": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "index": {"type": "integer"},
            "decision": {"type": "string", "enum": ["accept", "revise", "reject"]},
            "corrections": {"type": "array", "items": {
                "type": "object", "properties": {"field": {"type": "string"}, "value": _VAL},
                "required": ["field", "value"], "additionalProperties": False}},
            "drop_fields": {"type": "array", "items": {"type": "string"}},
            "rationale": {"type": "string"},
        },
        "required": ["index", "decision", "corrections", "drop_fields", "rationale"],
        "additionalProperties": False}}},
    "required": ["decisions"], "additionalProperties": False,
}


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", str(t).replace("−", "-").replace("–", "-").replace("±", " ± ")).strip().lower()


def _value_in(value, quote: str) -> bool:
    q = _norm(quote)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        cands = {f"{v:g}", f"{v:.1f}", f"{v:.2f}", f"{abs(v):g}", f"{abs(v):.1f}", f"{abs(v):.2f}"}
        if v.is_integer():
            cands.add(str(int(abs(v))))
        if v > 100:  # sizes quoted in µm, MW in Da
            cands |= {f"{v / 1000:g}", f"{v * 1000:g}"}
        q2 = q.replace(",", ".")
        return any(re.search(rf"(?<![\d.]){re.escape(c)}(?!\d)", q2) for c in cands)
    return _norm(value) in q or any(w in q for w in _norm(value).split() if len(w) > 3)


def check_grounding(report: dict, candidates: list[Formulation], source_text: str) -> dict[int, list[dict]]:
    """Verify the grounder's quotes in code. Returns facts per candidate index, with ``status``
    downgraded to ``unsupported`` when the quote is not in the paper or does not contain the value."""
    src = _norm(source_text)
    out: dict[int, list[dict]] = {}
    by_index = {int(r.get("index", -1)): r for r in (report.get("formulations") or [])}
    for i, f in enumerate(candidates):
        r = by_index.get(i, {})
        facts = {fa.get("field"): fa for fa in r.get("facts", []) if isinstance(fa, dict)}
        checked = []
        for field in FACT_FIELDS:
            value = getattr(f, field)
            if value is None:
                continue
            fa = dict(facts.get(field) or {"field": field, "status": "unsupported", "quote": None,
                                           "paper_value": None})
            fa["field"], fa["value"] = field, value
            quote = fa.get("quote")
            if fa.get("status") in ("supported", "contradicted"):
                if not quote or _norm(quote).strip(" .\"'") not in src:
                    fa["status"], fa["note"] = "unsupported", "auditor quote not found in paper"
                elif fa["status"] == "supported" and not _value_in(value, quote):
                    fa["status"], fa["note"] = "unsupported", "quote does not contain the value"
                elif fa["status"] == "contradicted" and fa.get("paper_value") is not None \
                        and not _value_in(fa["paper_value"], quote):
                    fa["paper_value"], fa["note"] = None, "paper value not in quote"
            checked.append(fa)
        out[i] = [{**c, "is_formulation": r.get("is_formulation", True)} for c in checked]
    return out


@dataclass
class ExtractionCommittee:
    extractor: object                       # LLMExtractor
    grounder: ChatClient | None = None
    judge: ChatClient | None = None
    max_chars: int = 60000

    @property
    def models(self) -> dict[str, str]:
        return {"extractor": self.extractor.client.name,
                "grounder": self.grounder.name if self.grounder else None,
                "judge": self.judge.name if self.judge else None}

    def extract(self, text: str, paper_id: str | None = None, tables_text: str = ""
                ) -> tuple[list[Formulation], list[dict]]:
        """Final formulations for one paper, plus an audit trail (one dict per candidate)."""
        from ..ner.llm_extractor import verify_formulation
        cands = self.extractor.extract(text, paper_id=paper_id)
        if not cands or self.grounder is None:
            return cands, []
        body = text[: self.max_chars]
        cand_json = json.dumps([{"index": i, **{k: getattr(f, k) for k in FACT_FIELDS},
                                 "evidence": f.evidence} for i, f in enumerate(cands)], ensure_ascii=False)
        try:
            report = chat_json(self.grounder, GROUNDER_SYSTEM,
                               GROUNDER_PROMPT.format(candidates=cand_json, text=body), GROUNDER_SCHEMA)
            grounding = check_grounding(report if isinstance(report, dict) else {"formulations": report},
                                        cands, body)
        except LLMFatalError:
            raise
        except (LLMError, ValueError, TypeError) as exc:
            log.warning("Evidence grounder failed for %s (%s); keeping extractor rows unjudged.", paper_id, exc)
            for f in cands:
                f.judge_decision = "unjudged"
            return cands, []
        for i, f in enumerate(cands):
            bad = [f"{fa['field']}:{fa['status']}" for fa in grounding.get(i, []) if fa["status"] != "supported"]
            f.grounding_flags = "; ".join(bad) or None

        decisions = {}
        if self.judge is not None:
            slim = {i: [{k: fa.get(k) for k in ("field", "value", "status", "quote", "paper_value", "note")
                         if fa.get(k) is not None} for fa in facts] for i, facts in grounding.items()}
            not_real = [i for i, facts in grounding.items() if facts and not facts[0].get("is_formulation", True)]
            checks = {i: f.verification_notes or "all numbers found" for i, f in enumerate(cands)}
            try:
                res = chat_json(self.judge, JUDGE_SYSTEM, JUDGE_PROMPT.format(
                    candidates=cand_json,
                    grounding=json.dumps({"facts": slim, "auditor_says_not_a_formulation": not_real},
                                         ensure_ascii=False),
                    checks=json.dumps(checks, ensure_ascii=False),
                    tables=(tables_text or "(none)")[:12000]), JUDGE_SCHEMA)
                decisions = {int(d["index"]): d for d in (res.get("decisions") or []) if "index" in d}
            except LLMFatalError:
                raise
            except (LLMError, ValueError, TypeError, KeyError) as exc:
                log.warning("Judge failed for %s (%s); keeping grounded rows unjudged.", paper_id, exc)

        final, audit = [], []
        for i, f in enumerate(cands):
            d = decisions.get(i)
            facts = {fa["field"]: fa for fa in grounding.get(i, [])}
            applied = []
            if d is None:
                f.judge_decision = "unjudged"
            else:
                f.judge_decision, f.judge_rationale = d["decision"], d.get("rationale")
                if d["decision"] == "revise":
                    for c in d.get("corrections") or []:
                        field, value = c.get("field"), c.get("value")
                        fa = facts.get(field)
                        # only values the auditor found (verbatim-checked) in the paper may be applied
                        if field in FACT_FIELDS and fa and fa.get("paper_value") is not None \
                                and _same(fa["paper_value"], value):
                            setattr(f, field, _coerce(field, value))
                            applied.append(f"{field}={value}")
                    for field in d.get("drop_fields") or []:
                        if field in FACT_FIELDS and getattr(f, field) is not None:
                            setattr(f, field, None)
                            applied.append(f"{field}=null")
            verify_formulation(f, body)
            audit.append({"paper_id": paper_id, "formulation_id": f.formulation_id,
                          "decision": f.judge_decision, "rationale": f.judge_rationale, "applied": applied,
                          "grounding": grounding.get(i, [])})
            if f.judge_decision != "reject":
                final.append(f)
        return final, audit


def _same(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) <= 1e-6 * max(1.0, abs(float(a)))
    except (TypeError, ValueError):
        return _norm(a) == _norm(b)


_LABELS = {"drug": "DRUG", "polymer": "POLYMER", "surfactant": "SURFACTANT", "method": "METHOD",
           "organic_solvent": "SOLVENT", "polymer_end_group": "END_GROUP"}


def _coerce(field: str, value):
    if field in NUMERIC_FIELDS:
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    from ..ner.lexicon import normalize
    return normalize(value, _LABELS[field]) if field in _LABELS else value
