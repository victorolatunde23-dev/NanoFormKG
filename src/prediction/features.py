"""Stage 7: multimodal fusion.

    X = concatenate([chemberta, kge, experimental_features])

* chemberta: chemical embeddings of drug, polymer and surfactant (optionally PCA-reduced)
* kge: KG embeddings of drug, polymer, surfactant and method nodes
* experimental_features: numeric formulation variables (NaN -> median, plus missingness flags)
  and one-hot method, organic solvent and polymer end group
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ..kge.store import EmbeddingStore
from ..schema import CONDITION_CATEGORICAL_COLUMNS, NUMERIC_INPUT_COLUMNS

ONEHOT_COLUMNS = ["method", *CONDITION_CATEGORICAL_COLUMNS]

CHEM_FIELDS = ["drug", "polymer", "surfactant"]
KGE_FIELDS = {"drug": "Drug", "polymer": "Polymer", "surfactant": "Surfactant", "method": "Method"}


@dataclass
class FusionFeaturizer:
    chem_embeddings: dict[str, np.ndarray] | None = None
    kge: EmbeddingStore | None = None
    use_chem: bool = True
    use_kge: bool = True
    use_experimental: bool = True
    chem_pca_dim: int | None = 32
    kge_pca_dim: int | None = None
    feature_names_: list[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> FusionFeaturizer:
        self.medians_ = df.reindex(columns=NUMERIC_INPUT_COLUMNS).astype(float).median().fillna(0.0)
        self.categories_ = {c: sorted(df[c].dropna().astype(str).unique()) if c in df else []
                            for c in ONEHOT_COLUMNS}
        self._chem_dim = len(next(iter(self.chem_embeddings.values()))) if self.chem_embeddings else 0
        self.chem_pca_ = None
        if self.use_chem and self._chem_dim and self.chem_pca_dim:
            mats = np.vstack(list(self.chem_embeddings.values()))
            k = min(self.chem_pca_dim, mats.shape[0], mats.shape[1])
            self.chem_pca_ = PCA(n_components=k, random_state=0).fit(mats)
        self.kge_pca_ = None
        if self.use_kge and self.kge is not None and self.kge_pca_dim:
            mats = np.vstack(list(self.kge.vectors.values()))
            k = min(self.kge_pca_dim, mats.shape[0], mats.shape[1])
            self.kge_pca_ = PCA(n_components=k, random_state=0).fit(mats)
        self.transform(df.head(1))  # populates feature_names_
        return self

    def _chem(self, name) -> np.ndarray:
        v = self.chem_embeddings.get(name) if (self.chem_embeddings and isinstance(name, str)) else None
        if v is None:
            v = np.zeros(self._chem_dim, dtype=np.float32)
        return self.chem_pca_.transform(v[None])[0] if self.chem_pca_ is not None else v

    def _kge(self, ntype: str, name) -> np.ndarray:
        v = self.kge.get(ntype, name if isinstance(name, str) else None)
        return self.kge_pca_.transform(v[None])[0] if self.kge_pca_ is not None else v

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        blocks, names = [], []
        n = len(df)
        if self.use_chem and self._chem_dim:
            for f in CHEM_FIELDS:
                col = df[f] if f in df else pd.Series([None] * n)
                m = np.vstack([self._chem(x) for x in col]) if n else np.zeros((0, 1))
                blocks.append(m)
                names += [f"chem_{f}_{i}" for i in range(m.shape[1])]
        if self.use_kge and self.kge is not None:
            for f, ntype in KGE_FIELDS.items():
                col = df[f] if f in df else pd.Series([None] * n)
                m = np.vstack([self._kge(ntype, x) for x in col]) if n else np.zeros((0, 1))
                blocks.append(m)
                names += [f"kge_{f}_{i}" for i in range(m.shape[1])]
        if self.use_experimental:
            num = df.reindex(columns=NUMERIC_INPUT_COLUMNS).astype(float)
            flags = num.isna().astype(float).to_numpy()
            blocks += [num.fillna(self.medians_).to_numpy(), flags]
            names += NUMERIC_INPUT_COLUMNS + [f"{c}_missing" for c in NUMERIC_INPUT_COLUMNS]
            for col, cats in self.categories_.items():
                vals = df[col] if col in df else pd.Series([None] * n)
                onehot = np.array([[1.0 if v == k else 0.0 for k in cats] for v in vals]).reshape(n, -1)
                blocks.append(onehot)
                names += [f"{col}_{k}" for k in cats]
        self.feature_names_ = names
        return np.hstack(blocks).astype(np.float32) if blocks else np.zeros((n, 0), dtype=np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)
