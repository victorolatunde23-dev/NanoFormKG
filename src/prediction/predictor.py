"""Train final per-target models on all data and predict new formulations (used by the dashboard)."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..schema import TARGET_COLUMNS
from .features import FusionFeaturizer
from .models import make_model


class FormulationPredictor:
    def __init__(self, featurizer: FusionFeaturizer, model_name: str = "random_forest",
                 targets: list[str] | None = None, random_state: int = 42):
        self.featurizer = featurizer
        self.model_name = model_name
        self.targets = targets or TARGET_COLUMNS
        self.random_state = random_state
        self.models: dict = {}

    def fit(self, df: pd.DataFrame) -> "FormulationPredictor":
        self.featurizer.fit(df)
        for t in self.targets:
            d = df.dropna(subset=[t])
            if len(d) < 5:
                continue
            m = make_model(self.model_name, self.random_state)
            m.fit(self.featurizer.transform(d), d[t].to_numpy(dtype=float))
            self.models[t] = m
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.featurizer.transform(df)
        out = pd.DataFrame(index=df.index)
        for t, m in self.models.items():
            p = m.predict(X)
            if t == "pdi":
                p = np.clip(p, 0, 1)
            elif t == "ee_pct":
                p = np.clip(p, 0, 100)
            elif t == "size_nm":
                p = np.maximum(p, 1.0)
            out[f"pred_{t}"] = p
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path

    @staticmethod
    def load(path: str | Path) -> "FormulationPredictor":
        with open(path, "rb") as fh:
            return pickle.load(fh)
