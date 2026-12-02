"""Stage 3 validation rules for extracted formulation records.

    Size > 0
    0 <= PDI <= 1
    -100 < Zeta < 100
    0 < EE <= 100

plus a soft plausibility range for size (1-5000 nm) that catches extraction errors.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

RULES: dict[str, tuple[str, callable]] = {
    "size_nm": ("Size > 0", lambda v: v > 0),
    "pdi": ("0 <= PDI <= 1", lambda v: 0 <= v <= 1),
    "zeta_mv": ("-100 < Zeta < 100", lambda v: -100 < v < 100),
    "ee_pct": ("0 < EE <= 100", lambda v: 0 < v <= 100),
}


# Soft plausibility ranges for nanoparticle formulations. Values outside them are almost always
# extraction errors (wrong column, missed µm unit), not real particles. Adjust if you work with
# larger carriers.
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "size_nm": (1.0, 5000.0),
}


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def validate_record(record: dict[str, Any], plausibility: bool = True) -> list[str]:
    """Return a list of violated rule descriptions (empty list = valid). Missing values pass."""
    errors = []
    if plausibility:
        for col, (lo, hi) in PLAUSIBLE.items():
            v = record.get(col)
            try:
                if not _is_missing(v) and float(v) > 0 and not lo <= float(v) <= hi:
                    errors.append(f"{col}={v} outside plausible range [{lo:g}, {hi:g}]")
            except (TypeError, ValueError):
                pass
    for col, (desc, check) in RULES.items():
        v = record.get(col)
        if _is_missing(v):
            continue
        try:
            if not check(float(v)):
                errors.append(f"{col}={v} violates {desc}")
        except (TypeError, ValueError):
            errors.append(f"{col}={v!r} is not numeric")
    return errors


def _cell_ok(col: str, v: Any, plausibility: bool) -> bool:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return False
    if col in RULES and not RULES[col][1](x):
        return False
    if plausibility and col in PLAUSIBLE and not PLAUSIBLE[col][0] <= x <= PLAUSIBLE[col][1]:
        return False
    return True


def validate_dataframe(df: pd.DataFrame, drop_invalid_values: bool = True,
                       plausibility: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate every row.

    Returns ``(clean_df, report_df)``. With ``drop_invalid_values`` the offending cell is set to NaN
    (the rest of the row is kept); otherwise invalid rows are dropped entirely.
    """
    df = df.copy()
    report = []
    bad_rows = []
    for idx, row in df.iterrows():
        errs = validate_record(row.to_dict(), plausibility)
        if not errs:
            continue
        report.append({"index": idx, "formulation_id": row.get("formulation_id"),
                       "paper_id": row.get("paper_id"), "errors": "; ".join(errs)})
        if drop_invalid_values:
            for col in set(RULES) | set(PLAUSIBLE):
                if col in df.columns and not _is_missing(row.get(col)) and not _cell_ok(col, row[col], plausibility):
                    df.at[idx, col] = float("nan")
        else:
            bad_rows.append(idx)
    if bad_rows:
        df = df.drop(index=bad_rows)
    return df, pd.DataFrame(report, columns=["index", "formulation_id", "paper_id", "errors"])
