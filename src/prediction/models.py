"""Regression models for Size, PDI, Zeta potential and EE.

Baselines: RandomForest, XGBoost, LightGBM. Deep learning: MLP (scikit-learn) and a Transformer
encoder over feature tokens (PyTorch, optional). All expose the scikit-learn fit/predict API.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..utils import has_module, optional_import


class TransformerRegressor(BaseEstimator, RegressorMixin):
    """Tabular Transformer encoder: each feature becomes a token (value * learned embedding +
    feature embedding), a [CLS] token is prepended, and its final state is regressed."""

    def __init__(self, d_model: int = 32, nhead: int = 4, num_layers: int = 2, epochs: int = 200,
                 lr: float = 1e-3, batch_size: int = 64, random_state: int = 0):
        self.d_model, self.nhead, self.num_layers = d_model, nhead, num_layers
        self.epochs, self.lr, self.batch_size, self.random_state = epochs, lr, batch_size, random_state

    def _build(self, n_features: int):
        torch = optional_import("torch", "ml")
        nn = torch.nn
        d = self.d_model
        self_nhead, self_layers = self.nhead, self.num_layers

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.value_proj = nn.Parameter(torch.randn(n_features, d) * 0.02)
                self.feat_emb = nn.Parameter(torch.randn(n_features, d) * 0.02)
                self.cls = nn.Parameter(torch.zeros(1, 1, d))
                layer = nn.TransformerEncoderLayer(d, self_nhead, dim_feedforward=2 * d, batch_first=True,
                                                   dropout=0.1)
                self.enc = nn.TransformerEncoder(layer, self_layers)
                self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

            def forward(self, x):
                tok = x.unsqueeze(-1) * self.value_proj + self.feat_emb
                tok = torch.cat([self.cls.expand(x.shape[0], -1, -1), tok], dim=1)
                return self.head(self.enc(tok)[:, 0]).squeeze(-1)

        return Net()

    def fit(self, X, y):
        torch = optional_import("torch", "ml")
        torch.manual_seed(self.random_state)
        self.scaler_ = StandardScaler().fit(X)
        self.y_mean_, self.y_std_ = float(np.mean(y)), float(np.std(y) or 1.0)
        Xt = torch.tensor(self.scaler_.transform(X), dtype=torch.float32)
        yt = torch.tensor((np.asarray(y) - self.y_mean_) / self.y_std_, dtype=torch.float32)
        self.net_ = self._build(X.shape[1])
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        self.net_.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(self.net_(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        return self

    def predict(self, X):
        torch = optional_import("torch", "ml")
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.tensor(self.scaler_.transform(X), dtype=torch.float32)).numpy()
        return out * self.y_std_ + self.y_mean_


def make_model(name: str, random_state: int = 42):
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=random_state)
    if name == "xgboost":
        xgb = optional_import("xgboost", "ml")
        return xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.8, random_state=random_state, n_jobs=-1)
    if name == "lightgbm":
        lgb = optional_import("lightgbm", "ml")
        return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                 colsample_bytree=0.8, random_state=random_state, verbose=-1)
    if name == "mlp":
        mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-3,
                                                           max_iter=2000, early_stopping=True,
                                                           random_state=random_state))
        # scale the target too: PDI (~0.1) and size (~200 nm) otherwise train very differently
        return TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
    if name == "transformer":
        return TransformerRegressor(random_state=random_state)
    raise ValueError(f"Unknown model '{name}'")


def available_models() -> list[str]:
    out = ["random_forest", "mlp"]
    if has_module("xgboost"):
        out.append("xgboost")
    if has_module("lightgbm"):
        out.append("lightgbm")
    if has_module("torch"):
        out.append("transformer")
    return out
