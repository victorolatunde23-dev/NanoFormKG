"""Stage 3: convert heterogeneous paper tables into the canonical formulation schema.

Canonical columns: Drug, Polymer, Surfactant, Method, DrugConc, PolymerConc, Size, PDI, Zeta, EE
(stored as drug, polymer, surfactant, method, drug_conc_mg, polymer_conc_mg, size_nm, pdi,
zeta_mv, ee_pct), followed by the Stage 3 validation rules.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..ner.lexicon import LEXICONS, normalize
from ..schema import FORMULATION_COLUMNS
from .units import (
    parse_la_pct,
    parse_mw_kda,
    parse_number,
    parse_percent,
    parse_ratio,
    parse_size_nm,
)
from .validation import validate_dataframe

# canonical column -> header regexes (first match wins, checked in order)
HEADER_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("formulation_id", re.compile(r"^(formulation|batch|code|sample|f\.?\s?no|run|#)\b", re.IGNORECASE)),
    ("drug_polymer_ratio", re.compile(r"(drug\s*[:/]\s*(polymer|plga|pcl|lipid|carrier)|\bd\s*[:/]\s*p\b)", re.IGNORECASE)),
    ("organic_aqueous_ratio", re.compile(r"(organic\s*[:/]\s*aqueous|\bo\s*[:/]\s*w\b|\bo/a\b|phase ratio)", re.IGNORECASE)),
    ("la_pct", re.compile(r"(\bla\s*[:/]\s*ga\b|lactide\s*[:/]\s*glycolide|lactide.*ratio|\bl\s*[:/]\s*g\b)", re.IGNORECASE)),
    ("polymer_mw_kda", re.compile(r"(polymer.*(\bmw\b|molecular weight)|^\s*mw\b|molecular weight|\bm\s*w\b)", re.IGNORECASE)),
    ("organic_solvent", re.compile(r"^\s*(organic\s+)?solvent", re.IGNORECASE)),
    ("polymer_end_group", re.compile(r"end[- ]?(group|cap)", re.IGNORECASE)),
    ("drug_conc_mg", re.compile(r"(drug).*(conc|amount|mg|content)|(conc|amount).*(drug)", re.IGNORECASE)),
    ("polymer_conc_mg", re.compile(r"(polymer|plga|pcl|chitosan).*(conc|amount|mg)|(conc|amount).*(polymer)", re.IGNORECASE)),
    ("surfactant_conc_pct", re.compile(r"(pva|tween|poloxamer|surfactant|stabili[sz]er).*(conc|%|amount)", re.IGNORECASE)),
    ("ee_pct", re.compile(r"(encapsulation|entrapment)|^\s*ee\b|ee\s*\(%\)|\bee%", re.IGNORECASE)),
    ("drug_loading_pct", re.compile(r"(drug loading|loading capacity|^\s*dl\b|dl\s*\(%\))", re.IGNORECASE)),
    ("pdi", re.compile(r"(pdi|polydispersity)", re.IGNORECASE)),
    ("zeta_mv", re.compile(r"(zeta|ζ|surface charge)", re.IGNORECASE)),
    ("size_nm", re.compile(r"(size|diameter|z-?ave|d\s*\(nm\)|\bnm\b)", re.IGNORECASE)),
    ("sonication_time_min", re.compile(r"sonicat", re.IGNORECASE)),
    ("ph", re.compile(r"^\s*ph\b", re.IGNORECASE)),
    ("temperature_c", re.compile(r"(temp|°c)", re.IGNORECASE)),
    ("mixing_rate_rpm", re.compile(r"(rpm|stirring|mixing)", re.IGNORECASE)),
    ("drug", re.compile(r"^\s*(drug|api|active|payload|cargo)\b", re.IGNORECASE)),
    ("polymer", re.compile(r"^\s*(polymer|matrix|carrier)\b", re.IGNORECASE)),
    ("surfactant", re.compile(r"^\s*(surfactant|stabili[sz]er|emulsifier)\b", re.IGNORECASE)),
    ("method", re.compile(r"(method|technique|preparation)", re.IGNORECASE)),
]

# Headers that match a canonical pattern but mean something else (checked before accepting a match).
HEADER_EXCLUDE: dict[str, re.Pattern] = {
    "size_nm": re.compile(r"(pore|sample|crystal|grain|mesh|wavelength|λ|lambda|absorb|emission|excitation|"
                          r"molecular|\bmw\b|\bmn\b|thickness|film|cell|step|batch size|population|fragment|bp\b)", re.IGNORECASE),
    "zeta_mv": re.compile(r"(conductivity|mobility)", re.IGNORECASE),
    "pdi": re.compile(r"(gpc|sec\b|mw/mn|đ\b)", re.IGNORECASE),  # polymer dispersity from GPC, not DLS PDI
}

PARSERS = {
    "drug_polymer_ratio": parse_ratio,
    "organic_aqueous_ratio": parse_ratio,
    "la_pct": parse_la_pct,
    "size_nm": parse_size_nm,
    "pdi": parse_number,
    "zeta_mv": parse_number,
    "ee_pct": parse_percent,
    "drug_loading_pct": parse_percent,
    "drug_conc_mg": parse_number,
    "polymer_conc_mg": parse_number,
    "surfactant_conc_pct": parse_number,
    "sonication_time_min": parse_number,
    "ph": parse_number,
    "temperature_c": parse_number,
    "mixing_rate_rpm": parse_number,
}

LABEL_FOR = {"drug": "DRUG", "polymer": "POLYMER", "surfactant": "SURFACTANT", "method": "METHOD",
             "organic_solvent": "SOLVENT", "polymer_end_group": "END_GROUP"}
# Fields filled from the paper's title/abstract when the table lacks them. Solvent and end group are
# only taken from the row or caption: abstracts mention washing/storage solvents too often.
PAPER_CONTEXT_FIELDS = {"drug", "polymer", "surfactant", "method"}


def map_headers(columns: list[str]) -> dict[str, str]:
    """Map raw table headers to canonical column names (unmatched headers are omitted)."""
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for col in columns:
        for canonical, pat in HEADER_PATTERNS:
            if canonical in used:
                continue
            if pat.search(str(col)):
                excl = HEADER_EXCLUDE.get(canonical)
                if excl is not None and excl.search(str(col)):
                    continue
                mapping[col] = canonical
                used.add(canonical)
                break
    return mapping


def _cell_str(v) -> str:
    """Cell as text; empty cells (NaN / None) become "" (pandas 3 keeps NaN through astype(str))."""
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


def _find_in_text(text: str, label: str) -> str | None:
    low = text.lower()
    for canonical, syns in LEXICONS[label].items():
        for s in [canonical.lower(), *syns]:
            if re.search(r"(?<![\w-])" + re.escape(s) + r"(?![\w])", low):
                return canonical
    return None


def normalize_table(df: pd.DataFrame, paper_id: str | None = None, context: str | list[str] = "",
                    table_idx: int = 0) -> pd.DataFrame:
    """Convert one raw table into canonical rows. ``context`` (caption / paper text) is used to fill
    drug/polymer/surfactant/method when the table doesn't have a column for them. A list of contexts
    is tried in order (e.g. ``[caption, title, abstract]``), so the caption wins over the abstract."""
    contexts = [context] if isinstance(context, str) else [c for c in context if c]
    mapping = map_headers([str(c) for c in df.columns])
    if not any(c in mapping.values() for c in ("size_nm", "pdi", "zeta_mv", "ee_pct")):
        return pd.DataFrame(columns=FORMULATION_COLUMNS)  # not a formulation/characterisation table
    out = pd.DataFrame(index=df.index)
    for raw, canonical in mapping.items():
        series = df[raw]
        if canonical == "polymer_mw_kda":
            out[canonical] = series.map(lambda v, h=str(raw): parse_mw_kda(_cell_str(v), h) if _cell_str(v) else None)
        elif canonical == "size_nm" and re.search(r"[µμu]m\b", str(raw)) and not re.search(r"\bnm\b", str(raw)):
            # unit given in the header only, e.g. "Diameter (µm)" with bare numbers in the cells
            out[canonical] = series.map(lambda v: parse_size_nm(f"{_cell_str(v)} µm") if _cell_str(v) else None)
        elif canonical in PARSERS:
            out[canonical] = series.map(PARSERS[canonical])
        elif canonical in LABEL_FOR:
            out[canonical] = series.map(lambda v, lab=LABEL_FOR[canonical]: normalize(v, lab))
        else:
            out[canonical] = series.map(_cell_str)
    for field, label in LABEL_FOR.items():
        if field not in out.columns or out[field].isna().all():
            # try row text first (e.g. "PLGA-Cur NP"), then table context
            row_text = df.apply(lambda r: " ".join(_cell_str(v) for v in r), axis=1)
            row_vals = row_text.map(lambda t, lab=label: _find_in_text(t, lab))
            usable = contexts if field in PAPER_CONTEXT_FIELDS else contexts[:1]
            ctx_val = next((v for v in (_find_in_text(c, label) for c in usable if c) if v), None)
            out[field] = row_vals.where(row_vals.notna(), ctx_val)
    pid = paper_id or "unknown"
    if "formulation_id" in out.columns:
        out["formulation_id"] = [f"{pid}_t{table_idx}_{str(v).strip() or i}" for i, v in enumerate(out["formulation_id"])]
    else:
        out["formulation_id"] = [f"{pid}_t{table_idx}_{i}" for i in range(len(out))]
    out["paper_id"] = paper_id
    out["source"] = "table"
    # drop rows without any measured target
    out = out.dropna(subset=[c for c in ("size_nm", "pdi", "zeta_mv", "ee_pct") if c in out.columns], how="all")
    return out.reindex(columns=FORMULATION_COLUMNS).reset_index(drop=True)


def normalize_tables(tables: list[pd.DataFrame], paper_id: str | None = None, context: str | list[str] = "",
                     validate: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalise and validate all tables of a paper. Returns ``(records, validation_report)``."""
    base = [context] if isinstance(context, str) else list(context)
    frames = [normalize_table(t, paper_id, [t.attrs.get("caption", ""), *base], i) for i, t in enumerate(tables)]
    frames = [f for f in frames if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=FORMULATION_COLUMNS)
    if validate and len(df):
        return validate_dataframe(df)
    return df, pd.DataFrame(columns=["index", "errors"])


def normalize_table_dir(table_dir: str | Path, text_dir: str | Path | None = None) -> pd.DataFrame:
    """Normalise every ``<paper_id>_tN.csv`` in a directory, using paper text as context if available."""
    import json

    table_dir = Path(table_dir)
    groups: dict[str, list[pd.DataFrame]] = {}
    for p in sorted(table_dir.glob("*_t*.csv")):
        pid = p.stem.rsplit("_t", 1)[0]
        groups.setdefault(pid, []).append((p, pd.read_csv(p, dtype=str, keep_default_na=False)))
    frames = []
    for pid, tables in groups.items():
        title = abstract = ""
        if text_dir and (Path(text_dir) / f"{pid}.json").exists():
            rec = json.loads((Path(text_dir) / f"{pid}.json").read_text(encoding="utf-8"))
            title, abstract = rec.get("title", ""), rec.get("abstract", "")
        for idx, (path, table) in enumerate(tables):
            cap_path = path.with_suffix(".caption.txt")
            caption = cap_path.read_text(encoding="utf-8") if cap_path.exists() else ""
            frames.append(normalize_table(table, pid, [caption, title, abstract], idx))
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=FORMULATION_COLUMNS)
    df, _ = validate_dataframe(pd.concat(frames, ignore_index=True))
    return df
