"""Target transforms. Particle size is right-skewed (tens of nm to microns), so it is modelled on a
log scale: errors become relative, and intervals become multiplicative (150 nm x/÷ 1.3)."""

from __future__ import annotations

import numpy as np

LOG_TARGETS = {"size_nm"}


def forward(target: str, y, log_targets=LOG_TARGETS):
    y = np.asarray(y, dtype=float)
    return np.log(np.maximum(y, 1e-6)) if target in log_targets else y


def inverse(target: str, y, log_targets=LOG_TARGETS):
    y = np.asarray(y, dtype=float)
    return np.exp(y) if target in log_targets else y


def clip(target: str, y):
    if target == "pdi":
        return np.clip(y, 0, 1)
    if target == "ee_pct":
        return np.clip(y, 0, 100)
    if target == "size_nm":
        return np.maximum(y, 1.0)
    return y


def conformal_quantile(abs_residuals, alpha: float = 0.1) -> float:
    """Split-conformal quantile: the ceil((n+1)(1-alpha))/n empirical quantile of |residuals|."""
    r = np.sort(np.asarray(abs_residuals, dtype=float))
    r = r[~np.isnan(r)]
    if len(r) == 0:
        return float("nan")
    k = int(np.ceil((len(r) + 1) * (1 - alpha))) - 1
    return float(r[min(max(k, 0), len(r) - 1)])
