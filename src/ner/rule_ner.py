"""Dictionary + regex NER. Always available (no heavy deps) and used as the baseline."""

from __future__ import annotations

import re

from ..schema import Entity
from .lexicon import lexicon_patterns

_NUM = r"[-−–]?\d+(?:\.\d+)?"
_PM = rf"(?:\s*(?:±|\+/-)\s*{_NUM})?"

# property -> list of regexes; group "v" captures the value
PROPERTY_PATTERNS: dict[str, list[re.Pattern]] = {
    "size_nm": [
        re.compile(rf"(?:particle size|size|diameter|z-average|hydrodynamic diameter)[^.;\d-]{{0,40}}?(?P<v>{_NUM}){_PM}\s*(?P<u>nm|µm|μm|um)\b", re.IGNORECASE),
        re.compile(rf"(?P<v>{_NUM}){_PM}\s*(?P<u>nm)\b", re.IGNORECASE),
    ],
    "pdi": [
        re.compile(rf"(?:PDI|polydispersity(?: index)?)[^.;\d]{{0,30}}?(?P<v>0?\.\d+|1\.0+|0|1){_PM}", re.IGNORECASE),
    ],
    "zeta_mv": [
        re.compile(rf"(?:zeta|ζ)[- ]?potential[^.;\d−–-]{{0,40}}?(?P<v>{_NUM}){_PM}\s*mV", re.IGNORECASE),
        re.compile(rf"(?P<v>[-−–+]\s?\d+(?:\.\d+)?){_PM}\s*mV", re.IGNORECASE),
    ],
    "ee_pct": [
        re.compile(rf"(?:encapsulation|entrapment) efficiency[^.;\d]{{0,40}}?(?P<v>{_NUM}){_PM}\s*%", re.IGNORECASE),
        re.compile(rf"\bEE\b[^.;\d]{{0,20}}?(?P<v>{_NUM}){_PM}\s*%"),
    ],
    "drug_loading_pct": [
        re.compile(rf"(?:drug loading|loading capacity)[^.;\d]{{0,40}}?(?P<v>{_NUM}){_PM}\s*%", re.IGNORECASE),
    ],
    "sonication_time_min": [
        re.compile(rf"sonicat\w*[^.;]{{0,40}}?(?:for\s+)?(?P<v>{_NUM})\s*(?P<u>min|minutes|s|sec|seconds)\b", re.IGNORECASE),
    ],
    "ph": [re.compile(r"\bpH\s*(?:of|=|was)?\s*(?P<v>\d{1,2}(?:\.\d+)?)")],
    "temperature_c": [re.compile(rf"(?P<v>{_NUM})\s*°\s*C\b")],
    "mixing_rate_rpm": [re.compile(r"(?P<v>\d+(?:\.\d+)?)\s*rpm\b", re.IGNORECASE)],
}


def _f(s: str) -> float:
    return float(s.replace("−", "-").replace("–", "-").replace(" ", ""))


class RuleBasedNER:
    """Lexicon matcher for DRUG / POLYMER / SURFACTANT / METHOD / PROPERTY / PROCESS_VAR."""

    def extract(self, text: str) -> list[Entity]:
        taken: list[tuple[int, int]] = []
        out: list[Entity] = []
        for pat, label, canonical in lexicon_patterns():
            for m in pat.finditer(text):
                s, e = m.span()
                if any(s < te and e > ts for ts, te in taken):
                    continue
                taken.append((s, e))
                out.append(Entity(text=m.group(0), label=label, start=s, end=e,
                                  normalized=canonical, source="rules"))
        return sorted(out, key=lambda x: x.start)


def extract_property_values(text: str) -> dict[str, list[float]]:
    """Find numeric property mentions (size, PDI, zeta, EE, loading, process variables) in text."""
    found: dict[str, list[float]] = {}
    for prop, patterns in PROPERTY_PATTERNS.items():
        vals: list[float] = []
        for pat in patterns:
            for m in pat.finditer(text):
                try:
                    v = _f(m.group("v"))
                except ValueError:
                    continue
                unit = (m.groupdict().get("u") or "").lower()
                if prop == "size_nm" and unit in {"µm", "μm", "um"}:
                    v *= 1000
                if prop == "sonication_time_min" and unit in {"s", "sec", "seconds"}:
                    v /= 60
                if v not in vals:
                    vals.append(v)
            if vals:
                break  # prefer the most specific pattern that matched
        if vals:
            found[prop] = vals
    return found
