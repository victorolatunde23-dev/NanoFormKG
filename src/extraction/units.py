"""Parse numeric values with units from table cells and free text.

Examples handled: "152.3 ± 4.1 nm", "0.12±0.02", "-23.5 mV", "85 %", "1.2 µm", "5 mg", "20 mg/mL".
"""

from __future__ import annotations

import math
import re

_NUM = r"[-+−–]?\d+(?:[.,]\d+)?"
_VALUE_RE = re.compile(rf"({_NUM})\s*(?:(?:±|\+/-|\+-)\s*({_NUM}))?\s*([a-zA-Zµμ%/°]*)")


def _to_float(s: str) -> float:
    return float(s.replace("−", "-").replace("–", "-").replace(",", "."))


def parse_value(cell) -> tuple[float | None, float | None, str]:
    """Return ``(mean, sd, unit)`` for the first number in ``cell``; ``(None, None, "")`` if none."""
    if cell is None:
        return None, None, ""
    if isinstance(cell, (int, float)):
        return (None, None, "") if isinstance(cell, float) and math.isnan(cell) else (float(cell), None, "")
    text = str(cell).strip()
    m = _VALUE_RE.search(text)
    if not m:
        return None, None, ""
    mean = _to_float(m.group(1))
    sd = _to_float(m.group(2)) if m.group(2) else None
    unit = (m.group(3) or "").replace("μ", "µ")
    return mean, sd, unit


def to_nm(value: float | None, unit: str) -> float | None:
    if value is None:
        return None
    u = unit.lower()
    if u.startswith("µm") or u.startswith("um"):
        return value * 1000.0
    return value


def parse_size_nm(cell) -> float | None:
    v, _, unit = parse_value(cell)
    return to_nm(v, unit)


def parse_percent(cell) -> float | None:
    v, _, _ = parse_value(cell)
    if v is None:
        return None
    # Fractions like 0.85 reported for EE are converted to percent.
    return v * 100 if 0 < v <= 1 and "%" not in str(cell) else v


def parse_number(cell) -> float | None:
    return parse_value(cell)[0]
