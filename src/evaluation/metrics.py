"""Metrics shared across stages."""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")}


def extraction_prf(gold: list[dict], pred: list[dict], fields: list[str], rel_tol: float = 0.05) -> dict:
    """Field-level precision / recall / F1 for extracted formulations vs. gold annotations.

    Records are aligned by position after sorting on (drug, polymer). Numeric fields match within
    ``rel_tol`` relative tolerance; strings match case-insensitively.
    """
    key = lambda r: (str(r.get("drug") or ""), str(r.get("polymer") or ""))
    gold, pred = sorted(gold, key=key), sorted(pred, key=key)
    tp = fp = fn = 0
    for i in range(max(len(gold), len(pred))):
        g = gold[i] if i < len(gold) else {}
        p = pred[i] if i < len(pred) else {}
        for f in fields:
            gv, pv = g.get(f), p.get(f)
            g_has = gv is not None and not (isinstance(gv, float) and math.isnan(gv))
            p_has = pv is not None and not (isinstance(pv, float) and math.isnan(pv))
            if p_has and g_has:
                if isinstance(gv, (int, float)) and isinstance(pv, (int, float)):
                    ok = abs(gv - pv) <= rel_tol * max(abs(gv), 1e-9)
                else:
                    ok = str(gv).strip().lower() == str(pv).strip().lower()
                tp += ok
                fp += not ok
                fn += not ok
            elif p_has:
                fp += 1
            elif g_has:
                fn += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def ranking_metrics(y_true, scores) -> dict[str, float]:
    """Binary link-prediction metrics (AUC, average precision)."""
    y_true, scores = np.asarray(y_true), np.asarray(scores)
    if len(set(y_true.tolist())) < 2:
        return {"auc": float("nan"), "ap": float("nan")}
    return {"auc": float(roc_auc_score(y_true, scores)), "ap": float(average_precision_score(y_true, scores))}
