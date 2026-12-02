"""5-fold cross-validation with MAE / RMSE / R² for each target and model.

Fusion features are re-fitted inside each fold (no leakage of medians / PCA from the test fold).
Use ``group_col='paper_id'`` for GroupKFold so formulations from one paper never span train and test.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from ..evaluation.metrics import regression_metrics
from .features import FusionFeaturizer
from .models import make_model


def cross_validate(df: pd.DataFrame, target: str, model_name: str,
                   featurizer_factory: Callable[[], FusionFeaturizer], n_splits: int = 5,
                   random_state: int = 42, group_col: str | None = None) -> dict:
    data = df.dropna(subset=[target]).reset_index(drop=True)
    y = data[target].to_numpy(dtype=float)
    if group_col and group_col in data and data[group_col].nunique() >= n_splits:
        splits = GroupKFold(n_splits=n_splits).split(data, y, groups=data[group_col])
    else:
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(data)
    preds = np.full(len(y), np.nan)
    fold_metrics = []
    for tr, te in splits:
        feat = featurizer_factory()
        Xtr = feat.fit_transform(data.iloc[tr])
        Xte = feat.transform(data.iloc[te])
        model = make_model(model_name, random_state)
        model.fit(Xtr, y[tr])
        preds[te] = model.predict(Xte)
        fold_metrics.append(regression_metrics(y[te], preds[te]))
    fm = pd.DataFrame(fold_metrics)
    return {"target": target, "model": model_name, "n": len(y),
            **{f"{k}_mean": fm[k].mean() for k in fm}, **{f"{k}_std": fm[k].std() for k in fm},
            "oof_pred": preds, "y_true": y}


def benchmark(df: pd.DataFrame, targets: list[str], models: list[str],
              featurizer_factory: Callable[[], FusionFeaturizer], n_splits: int = 5,
              random_state: int = 42, group_col: str | None = None) -> pd.DataFrame:
    rows = []
    for t in targets:
        for m in models:
            r = cross_validate(df, t, m, featurizer_factory, n_splits, random_state, group_col)
            rows.append({k: v for k, v in r.items() if k not in ("oof_pred", "y_true")})
    return pd.DataFrame(rows)
