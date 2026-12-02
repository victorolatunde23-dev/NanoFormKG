"""LLM-based structured extraction of formulations from paper text (Stage 2, "LLM extraction").

Default backend is the Anthropic API (Claude Opus 5.5) with a JSON schema output constraint, so the
response is always valid JSON. Any other backend can be plugged in by passing ``complete_fn``: a
callable taking a prompt string and returning the model's JSON text.
"""

from __future__ import annotations

import json
import os
import re
from typing import Callable

from ..schema import Formulation
from ..utils import get_logger, optional_import
from .lexicon import normalize

log = get_logger(__name__)

EXTRACTION_PROMPT = """You are extracting nanoparticle formulation data from a scientific paper.

For every distinct nanoparticle formulation reported in the text, extract:
Drug, Polymer, Surfactant, Method, DrugConc (mg), PolymerConc (mg), Size (nm), PDI,
Zeta Potential (mV), Encapsulation Efficiency (%).

Rules:
- Only report values stated in the text. Use null when a value is not reported; never guess.
- Report means only (drop ± SD). Convert µm to nm.
- One object per formulation; if the paper optimises several formulations, list each one.

Return JSON only.

PAPER TEXT:
<<<
{text}
>>>"""

_NUM = {"type": ["number", "null"]}
_STR = {"type": ["string", "null"]}
FORMULATION_SCHEMA = {
    "type": "object",
    "properties": {
        "formulations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "drug": _STR, "polymer": _STR, "surfactant": _STR, "method": _STR,
                    "drug_conc_mg": _NUM, "polymer_conc_mg": _NUM,
                    "size_nm": _NUM, "pdi": _NUM, "zeta_mv": _NUM, "ee_pct": _NUM,
                },
                "required": ["drug", "polymer", "surfactant", "method", "drug_conc_mg",
                             "polymer_conc_mg", "size_nm", "pdi", "zeta_mv", "ee_pct"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["formulations"],
    "additionalProperties": False,
}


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
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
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
            for field, label in (("drug", "DRUG"), ("polymer", "POLYMER"),
                                 ("surfactant", "SURFACTANT"), ("method", "METHOD")):
                setattr(f, field, normalize(getattr(f, field), label))
            out.append(f)
        return out
