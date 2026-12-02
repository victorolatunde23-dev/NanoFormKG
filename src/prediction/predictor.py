"""Final per-target models trained on all data, with uncertainty (used by the dashboard and design).

For each target the predictor stores:
* the main model (fitted on all rows),
* a conformal 90% interval half-width ``q`` from cross-validated residuals (on the log scale for size,
  so size intervals are multiplicative),
* a small bootstrap ensemble whose spread ``std`` ranks *which* predictions are least certain; the
  design module uses it for expected improvement.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from ..schema import TARGET_COLUMNS
from . import targets as T
from .features import FusionFeaturizer
from .models import MULTITASK_MODELS, make_model


class FormulationPredictor:
    def __init__(self, featurizer: FusionFeaturizer, model_name: str = "random_forest",
                 targets: list[str] | None = None, random_state: int = 42, alpha: float = 0.1,
                 n_ensemble: int = 8, group_col: str | None = "paper_id"):
        if model_name in MULTITASK_MODELS:
            model_name = "random_forest"  # per-target predictor; multi-task is benchmarked in CV only
        self.featurizer = featurizer
        self.model_name = model_name
        self.targets = targets or TARGET_COLUMNS
        self.random_state = random_state
        self.alpha = alpha
        self.n_ensemble = n_ensemble
        self.group_col = group_col
        self.models: dict = {}
        self.ensembles: dict = {}
        self.q: dict[str, float] = {}

    def _oof_residuals(self, X, yt, groups) -> np.ndarray:
        n = len(yt)
        k = min(5, n)
        if groups is not None and pd.Series(groups).nunique() >= k:
            splits = GroupKFold(n_splits=k).split(X, groups=groups)
        else:
            splits = KFold(n_splits=k, shuffle=True, random_state=self.random_state).split(X)
        pred = np.full(n, np.nan)
        for tr, te in splits:
            m = make_model(self.model_name, self.random_state)
            m.fit(X[tr], yt[tr])
            pred[te] = m.predict(X[te])
        return np.abs(yt - pred)

    def fit(self, df: pd.DataFrame) -> FormulationPredictor:
        self.featurizer.fit(df)
        rng = np.random.default_rng(self.random_state)
        for t in self.targets:
            d = df.dropna(subset=[t])
            if len(d) < 5:
                continue
            X = self.featurizer.transform(d)
            yt = T.forward(t, d[t].to_numpy(dtype=float))
            groups = d[self.group_col].to_numpy() if self.group_col and self.group_col in d else None
            self.q[t] = T.conformal_quantile(self._oof_residuals(X, yt, groups), self.alpha)
            m = make_model(self.model_name, self.random_state)
            m.fit(X, yt)
            self.models[t] = m
            members = []
            for b in range(self.n_ensemble):
                idx = rng.integers(0, len(yt), len(yt))
                mb = make_model(self.model_name, self.random_state + b + 1)
                mb.fit(X[idx], yt[idx])
                members.append(mb)
            self.ensembles[t] = members
        return self

    def predict(self, df: pd.DataFrame, intervals: bool = True) -> pd.DataFrame:
        X = self.featurizer.transform(df)
        out = pd.DataFrame(index=df.index)
        for t, m in self.models.items():
            pt = m.predict(X)
            out[f"pred_{t}"] = T.clip(t, T.inverse(t, pt))
            if intervals:
                q = self.q.get(t, np.nan)
                out[f"lo_{t}"] = T.clip(t, T.inverse(t, pt - q))
                out[f"hi_{t}"] = T.clip(t, T.inverse(t, pt + q))
                if self.ensembles.get(t):
                    ens = np.column_stack([T.inverse(t, mb.predict(X)) for mb in self.ensembles[t]])
                    out[f"std_{t}"] = ens.std(axis=1)
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path

    @staticmethod
    def load(path: str | Path) -> FormulationPredictor:
        with open(path, "rb") as fh:
            return pickle.load(fh)
