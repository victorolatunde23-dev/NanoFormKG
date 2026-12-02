"""LLM-based structured extraction of formulations from paper text (Stage 2, "LLM extraction").

Default backend is the Anthropic API (Claude Opus 5.5) with a JSON schema output constraint, so the
response is always valid JSON. Any other backend can be plugged in by passing ``complete_fn``: a
callable taking a prompt string and returning the model's JSON text.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable

from ..schema import Formulation
from ..utils import get_logger, optional_import
from .lexicon import normalize

log = get_logger(__name__)

# Bump when the prompt or schema changes: cached LLM results from an older version are re-extracted.
PROMPT_VERSION = 2

EXTRACTION_PROMPT = """You are extracting nanoparticle formulation data from a scientific paper.

For every distinct nanoparticle formulation reported in the text, extract:
Drug, Polymer, Surfactant, Method, DrugConc (mg), PolymerConc (mg), Size (nm), PDI,
Zeta Potential (mV), Encapsulation Efficiency (%).
Also extract, when reported: organic solvent; polymer molecular weight (kDa); for PLGA the lactide
percentage (50 for 50:50, 75 for 75:25); polymer end group ("Acid" or "Ester"); drug:polymer mass
ratio (as a number, 1:10 -> 0.1); organic:aqueous phase volume ratio (as a number, 1:5 -> 0.2).

Rules:
- Only report values stated in the paper. Use null when a value is not reported; never guess.
- Report means only (drop ± SD). Convert µm to nm, Da to kDa.
- One object per formulation; if the paper optimises several formulations, list each one.
- Ignore blank (drug-free) nanoparticles unless they are the only formulation.
- In "evidence", copy verbatim the sentence(s) or table row(s) the numbers come from (at most 400
  characters), so each value can be checked against the paper.

Return JSON only.

PAPER TEXT:
<<<
{text}
>>>"""

_NUM = {"type": ["number", "null"]}
_STR = {"type": ["string", "null"]}
_FIELDS = {
    "drug": _STR, "polymer": _STR, "surfactant": _STR, "method": _STR,
    "organic_solvent": _STR, "polymer_end_group": _STR,
    "drug_conc_mg": _NUM, "polymer_conc_mg": _NUM, "polymer_mw_kda": _NUM, "la_pct": _NUM,
    "drug_polymer_ratio": _NUM, "organic_aqueous_ratio": _NUM,
    "size_nm": _NUM, "pdi": _NUM, "zeta_mv": _NUM, "ee_pct": _NUM,
    "evidence": {"type": "string"},
}
FORMULATION_SCHEMA = {
    "type": "object",
    "properties": {
        "formulations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": _FIELDS,
                "required": list(_FIELDS),
                "additionalProperties": False,
            },
        }
    },
    "required": ["formulations"],
    "additionalProperties": False,
}

# Numeric fields checked against the source text by ``verify_formulation``. Ratios are often
# derived (1:10 -> 0.1) so they are not required to appear verbatim.
VERIFIED_FIELDS = ["drug_conc_mg", "polymer_conc_mg", "polymer_mw_kda", "la_pct", "size_nm", "pdi",
                   "zeta_mv", "ee_pct"]


def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.replace("−", "-").replace("–", "-").replace(",", ".")).lower()


def _number_in(value: float, text: str) -> bool:
    candidates = {f"{value:g}", f"{value:.1f}", f"{value:.2f}", f"{value:.3f}"}
    if float(value).is_integer():
        candidates.add(str(int(value)))
    if value < 0:  # "-23.5" may appear as "- 23.5" or just "23.5" next to a minus sign
        candidates |= {c.lstrip("-") for c in candidates}
    return any(re.search(rf"(?<![\d.]){re.escape(c)}(?![\d])", text) for c in candidates)


def verify_formulation(f: Formulation, source_text: str) -> Formulation:
    """Check each extracted number against the paper text (and the evidence quote against the text).

    Sets ``f.verified`` and ``f.verification_notes``. A value counts as found if it appears in the
    source in any common formatting; sizes also pass if found in µm, MW if found in Da, LA% if the
    LA:GA ratio appears.
    """
    src = _norm_text(source_text)
    missing = []
    for field in VERIFIED_FIELDS:
        v = getattr(f, field)
        if v is None:
            continue
        v = float(v)
        ok = _number_in(v, src)
        if not ok and field == "size_nm":
            ok = _number_in(v / 1000, src)
        if not ok and field == "polymer_mw_kda":
            ok = _number_in(v * 1000, src)
        if not ok and field == "la_pct":
            ok = bool(re.search(rf"{v:g}\s*[:/]\s*{100 - v:g}", src))
        if not ok:
            missing.append(f"{field}={v:g}")
    if f.evidence:
        ev = _norm_text(f.evidence).strip(" .\"'")
        words = ev.split()
        # evidence may be stitched from several places; require most 6-word windows to be verbatim
        windows = [" ".join(words[i:i + 6]) for i in range(0, max(1, len(words) - 5), 3)]
        hits = sum(w in src for w in windows)
        if windows and hits / len(windows) < 0.6:
            missing.append("evidence quote not found verbatim")
    f.verified = not missing
    f.verification_notes = "; ".join(missing) or None
    return f


def anthropic_complete_fn(model: str = "claude-opus-5-5", effort: str = "low",
                          max_tokens: int = 4000, schema: dict | None = FORMULATION_SCHEMA) -> Callable[[str], str]:
    """Build a ``complete_fn`` backed by the Anthropic Messages API.

    Credentials are resolved by the SDK (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile).
    Server-side refusal fallbacks are enabled so a declined request is retried on a fallback model.
    """
    anthropic = optional_import("anthropic", "llm")
    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        output_config: dict = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        response = client.beta.messages.create(
            model=model,
            max_tokens=max_tokens,
            betas=["server-side-fallback-2026-07-01"],
            extra_body={"fallbacks": "default"},  # works on SDK versions without a typed `fallbacks` arg
            output_config=output_config,
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("LLM declined the extraction request")
        return next(b.text for b in response.content if b.type == "text")

    return complete


def parse_json_response(text: str) -> dict:
    """Parse JSON from a model response, tolerating code fences and surrounding prose."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        if start < 0:
            raise
        return json.loads(text[start:])


class LLMExtractor:
    def __init__(self, complete_fn: Callable[[str], str] | None = None, max_chars: int = 60000, **llm_kwargs):
        if complete_fn is None:
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                log.warning("No ANTHROPIC_API_KEY set; the SDK will try other configured credentials.")
            complete_fn = anthropic_complete_fn(**llm_kwargs)
        self.complete_fn = complete_fn
        self.max_chars = max_chars

    def extract(self, text: str, paper_id: str | None = None) -> list[Formulation]:
        if len(text) > self.max_chars:
            log.warning("Paper %s has %d chars; sending the first %d (raise ner.llm.max_chars to send more).",
                        paper_id, len(text), self.max_chars)
        raw = self.complete_fn(EXTRACTION_PROMPT.format(text=text[: self.max_chars]))
        data = parse_json_response(raw)
        items = data.get("formulations", data) if isinstance(data, dict) else data
        out = []
        for i, item in enumerate(items or []):
            item = {k.lower(): v for k, v in item.items()}
            alias = {"drugconc": "drug_conc_mg", "polymerconc": "polymer_conc_mg", "size": "size_nm",
                     "zeta": "zeta_mv", "zeta potential": "zeta_mv", "encapsulation efficiency": "ee_pct",
                     "ee": "ee_pct"}
            item = {alias.get(k, k): v for k, v in item.items()}
            f = Formulation.from_dict({**item, "formulation_id": f"{paper_id or 'doc'}_llm_{i}",
                                       "paper_id": paper_id, "source": "llm"})
            for field, label in (("drug", "DRUG"), ("polymer", "POLYMER"), ("surfactant", "SURFACTANT"),
                                 ("method", "METHOD"), ("organic_solvent", "SOLVENT"),
                                 ("polymer_end_group", "END_GROUP")):
                setattr(f, field, normalize(getattr(f, field), label))
            out.append(verify_formulation(f, text))
        return out
