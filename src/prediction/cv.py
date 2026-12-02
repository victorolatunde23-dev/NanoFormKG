"""5-fold cross-validation with MAE / RMSE / R² for each target and model, plus conformal intervals.

* Fusion features are re-fitted inside each fold (no leakage of medians / PCA from the test fold).
* ``group_col='paper_id'`` gives GroupKFold, so formulations from one paper never span train and test.
* Size is modelled on a log scale (see ``targets.py``); metrics are always reported in original units.
* Conformal 90% intervals are calibrated on the other folds' residuals and checked on the held-out
  fold, so ``pi90_coverage`` is an honest estimate (it should be close to 0.90).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from ..evaluation.metrics import regression_metrics
from ..utils import get_logger
from . import targets as T
from .features import FusionFeaturizer
from .models import MULTITASK_MODELS, make_model

log = get_logger(__name__)


def _splits(data: pd.DataFrame, n_splits: int, random_state: int, group_col: str | None):
    if group_col and group_col in data and data[group_col].nunique() >= n_splits:
        return list(GroupKFold(n_splits=n_splits).split(data, groups=data[group_col]))
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(data))


def _interval_stats(target: str, y: np.ndarray, pred_t: np.ndarray, splits, alpha: float) -> dict:
    """Fold-wise conformal check. ``pred_t`` is in transformed space."""
    resid = np.abs(T.forward(target, y) - pred_t)
    covered, widths = [], []
    for tr, te in splits:
        q = T.conformal_quantile(resid[tr], alpha)
        lo, hi = T.inverse(target, pred_t[te] - q), T.inverse(target, pred_t[te] + q)
        covered.extend(((y[te] >= lo) & (y[te] <= hi)).tolist())
        widths.extend(((hi - lo) / 2).tolist())
    return {"pi90_coverage": float(np.mean(covered)), "pi90_halfwidth": float(np.median(widths))}


def cross_validate(df: pd.DataFrame, target: str, model_name: str,
                   featurizer_factory: Callable[[], FusionFeaturizer], n_splits: int = 5,
                   random_state: int = 42, group_col: str | None = None, alpha: float = 0.1) -> dict:
    data = df.dropna(subset=[target]).reset_index(drop=True)
    y = data[target].to_numpy(dtype=float)
    splits = _splits(data, n_splits, random_state, group_col)
    pred_t = np.full(len(y), np.nan)
    fold_metrics = []
    for tr, te in splits:
        feat = featurizer_factory()
        Xtr = feat.fit_transform(data.iloc[tr])
        Xte = feat.transform(data.iloc[te])
        model = make_model(model_name, random_state)
        model.fit(Xtr, T.forward(target, y[tr]))
        pred_t[te] = model.predict(Xte)
        fold_metrics.append(regression_metrics(y[te], T.clip(target, T.inverse(target, pred_t[te]))))
    preds = T.clip(target, T.inverse(target, pred_t))
    fm = pd.DataFrame(fold_metrics)
    return {"target": target, "model": model_name, "n": len(y),
            **{f"{k}_mean": fm[k].mean() for k in fm}, **{f"{k}_std": fm[k].std() for k in fm},
            **_interval_stats(target, y, pred_t, splits, alpha),
            "oof_pred": preds, "y_true": y}


def cross_validate_multitask(df: pd.DataFrame, targets: list[str], featurizer_factory, n_splits: int = 5,
                             random_state: int = 42, group_col: str | None = None, alpha: float = 0.1,
                             model_name: str = "multitask_mlp") -> list[dict]:
    """One multi-task model per fold; rows need at least one target. Returns one result per target."""
    data = df.dropna(subset=targets, how="all").reset_index(drop=True)
    Y = np.column_stack([data[t].to_numpy(dtype=float) for t in targets])
    Yt = np.column_stack([T.forward(t, Y[:, i]) for i, t in enumerate(targets)])
    splits = _splits(data, n_splits, random_state, group_col)
    P = np.full(Y.shape, np.nan)
    for tr, te in splits:
        feat = featurizer_factory()
        model = make_model(model_name, random_state)
        model.fit(feat.fit_transform(data.iloc[tr]), Yt[tr])
        P[te] = model.predict(feat.transform(data.iloc[te]))
    results = []
    for i, t in enumerate(targets):
        has = ~np.isnan(Y[:, i])
        idx = np.flatnonzero(has)
        remap = {j: k for k, j in enumerate(idx)}
        sub_splits = [(np.array([remap[j] for j in tr if has[j]]), np.array([remap[j] for j in te if has[j]]))
                      for tr, te in splits]
        y, pt = Y[has, i], P[has, i]
        fold = [regression_metrics(y[te], T.clip(t, T.inverse(t, pt[te]))) for _, te in sub_splits if len(te) > 1]
        fm = pd.DataFrame(fold)
        results.append({"target": t, "model": model_name, "n": int(has.sum()),
                        **{f"{k}_mean": fm[k].mean() for k in fm}, **{f"{k}_std": fm[k].std() for k in fm},
                        **_interval_stats(t, y, pt, sub_splits, alpha)})
    return results


def benchmark(df: pd.DataFrame, targets: list[str], models: list[str],
              featurizer_factory: Callable[[], FusionFeaturizer], n_splits: int = 5,
              random_state: int = 42, group_col: str | None = None) -> pd.DataFrame:
    rows = []
    for m in models:
        try:
            if m in MULTITASK_MODELS:
                rows.extend(cross_validate_multitask(df, targets, featurizer_factory, n_splits, random_state,
                                                     group_col, model_name=m))
                continue
            for t in targets:
                r = cross_validate(df, t, m, featurizer_factory, n_splits, random_state, group_col)
                rows.append({k: v for k, v in r.items() if k not in ("oof_pred", "y_true")})
        except Exception as exc:  # e.g. TabPFN installed but its gated weights are not downloaded
            log.warning("Skipping model %s: %s", m, str(exc).splitlines()[0][:300])
    return pd.DataFrame(rows).sort_values(["target", "model"]).reset_index(drop=True)
