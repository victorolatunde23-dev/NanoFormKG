"""Stage 3 validation rules for extracted formulation records.

    Size > 0
    0 <= PDI <= 1
    -100 < Zeta < 100
    0 < EE <= 100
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


def _is_missing(v: Any) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def validate_record(record: dict[str, Any]) -> list[str]:
    """Return a list of violated rule descriptions (empty list = valid). Missing values pass."""
    errors = []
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


def validate_dataframe(df: pd.DataFrame, drop_invalid_values: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate every row.

    Returns ``(clean_df, report_df)``. With ``drop_invalid_values`` the offending cell is set to NaN
    (the rest of the row is kept); otherwise invalid rows are dropped entirely.
    """
    df = df.copy()
    report = []
    bad_rows = []
    for idx, row in df.iterrows():
        errs = validate_record(row.to_dict())
        if not errs:
            continue
        report.append({"index": idx, "errors": "; ".join(errs)})
        if drop_invalid_values:
            for col, (_, check) in RULES.items():
                if col in df.columns and not _is_missing(row.get(col)):
                    try:
                        ok = check(float(row[col]))
                    except (TypeError, ValueError):
                        ok = False
                    if not ok:
                        df.at[idx, col] = float("nan")
        else:
            bad_rows.append(idx)
    if bad_rows:
        df = df.drop(index=bad_rows)
    return df, pd.DataFrame(report, columns=["index", "errors"])
