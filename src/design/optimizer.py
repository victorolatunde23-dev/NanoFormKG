"""Suggest new formulations most likely to hit a target profile.

Approach (pool-based Bayesian optimisation, as used with tree-ensemble surrogates):

1. **Candidates.** Start from real formulations (preferring those with the chosen drug), keep the drug
   fixed, and vary components and process variables within the ranges seen in the data. Components
   are only swapped for ones observed with the same preparation method, so suggestions stay
   chemically sensible.
2. **Surrogate.** ``FormulationPredictor`` gives a mean and an ensemble spread (uncertainty) for every
   property.
3. **Acquisition.** Expected improvement on the objective (e.g. maximise EE) multiplied by the
   probability that every constraint holds (e.g. 100 <= size <= 200 nm, PDI <= 0.2), treating each
   prediction as normal with the ensemble spread.
4. **Diversity.** Suggestions are picked greedily so they don't all share the same components.

Each suggestion reports its nearest real formulation, a ``novelty`` score (distance to that
neighbour divided by the typical neighbour distance between real formulations) and ``outside_data``
when novelty exceeds 2, since predictions there are least reliable. ``new_combination`` marks
polymer/surfactant/method combinations never reported in the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import erf, sqrt

import numpy as np
import pandas as pd

from ..prediction.predictor import FormulationPredictor
from ..schema import CONDITION_CATEGORICAL_COLUMNS, NUMERIC_INPUT_COLUMNS

SWAPPABLE = ["polymer", "surfactant", "organic_solvent"]
POLYMER_ATTRS = ["polymer_mw_kda", "la_pct", "polymer_end_group"]  # travel with the polymer when it is swapped
LOG_SAMPLED = {"drug_conc_mg", "polymer_conc_mg", "polymer_mw_kda", "mixing_rate_rpm", "organic_aqueous_ratio"}
DERIVED = {"drug_polymer_ratio", "drug_logp"}


@dataclass
class DesignSpec:
    drug: str
    objective: str = "ee_pct"
    maximize: bool = True
    constraints: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    fixed: dict[str, object] = field(default_factory=dict)  # e.g. {"method": "Nanoprecipitation"}


def _phi(z):
    return np.exp(-0.5 * z ** 2) / sqrt(2 * np.pi)


def _Phi(z):
    return 0.5 * (1 + np.vectorize(erf)(z / sqrt(2)))


def expected_improvement(mu, sigma, best, maximize=True):
    sigma = np.maximum(sigma, 1e-9)
    imp = (mu - best) if maximize else (best - mu)
    z = imp / sigma
    return imp * _Phi(z) + sigma * _phi(z)


def prob_within(mu, sigma, lo, hi):
    sigma = np.maximum(sigma, 1e-9)
    p_hi = _Phi((hi - mu) / sigma) if hi is not None else 1.0
    p_lo = _Phi((lo - mu) / sigma) if lo is not None else 0.0
    return np.clip(p_hi - p_lo, 0, 1)


def generate_candidates(data: pd.DataFrame, spec: DesignSpec, n: int = 2000, seed: int = 0,
                        perturb: float = 0.35) -> pd.DataFrame:
    """Local perturbations of real formulations (each numeric variable re-sampled with prob ``perturb``)."""
    rng = np.random.default_rng(seed)
    pool_data = data
    for k, v in spec.fixed.items():  # fixed categorical choices restrict where components come from
        if k in data and isinstance(v, str):
            m = data[k].astype(str).str.lower() == v.lower()
            if not m.any():
                raise ValueError(f"No formulations with {k} = {v!r} to design from")
            pool_data = pool_data[m.reindex(pool_data.index, fill_value=False)]
    data_c = pool_data
    same = data_c[data_c["drug"] == spec.drug]
    base = same if len(same) >= 3 else data_c
    # components observed with each method keep swaps sensible (no chitosan by nanoprecipitation)
    by_method = {m: g for m, g in data_c.groupby("method")} if "method" in data_c else {}
    num_cols = [c for c in NUMERIC_INPUT_COLUMNS if c in data and c not in DERIVED and data[c].notna().any()]
    lo = {c: data[c].quantile(0.05) for c in num_cols}
    hi = {c: data[c].quantile(0.95) for c in num_cols}
    logp = data.loc[data["drug"] == spec.drug, "drug_logp"].dropna() if "drug_logp" in data else pd.Series(dtype=float)
    rows = []
    for _ in range(n):
        r = base.iloc[int(rng.integers(len(base)))].to_dict()
        r["drug"] = spec.drug
        pool = by_method.get(r.get("method"), data_c)
        for c in SWAPPABLE:
            if c in pool and rng.random() < 0.5:
                opts = pool[c].dropna().unique()
                if len(opts):
                    r[c] = rng.choice(opts)
                    if c == "polymer":  # take MW / LA:GA / end group from a real formulation of that polymer
                        donors = pool[pool["polymer"] == r[c]]
                        donor = donors.iloc[int(rng.integers(len(donors)))]
                        for a in POLYMER_ATTRS:
                            if a in donor:
                                r[a] = donor[a]
        for c in num_cols:
            # only vary variables the formulation actually reports (no LA:GA ratio for PCL)
            if pd.notna(r.get(c)) and rng.random() < perturb and pd.notna(lo[c]) and pd.notna(hi[c]) and hi[c] > lo[c]:
                if c in LOG_SAMPLED and lo[c] > 0:
                    r[c] = float(np.exp(rng.uniform(np.log(lo[c]), np.log(hi[c]))))
                else:
                    r[c] = float(rng.uniform(lo[c], hi[c]))
        r.update(spec.fixed)
        if r.get("drug_conc_mg") and r.get("polymer_conc_mg"):
            r["drug_polymer_ratio"] = r["drug_conc_mg"] / r["polymer_conc_mg"]
        if len(logp):
            r["drug_logp"] = float(logp.iloc[0])
        rows.append(r)
    cand = pd.DataFrame(rows)
    for c in ("formulation_id", "paper_id", "size_nm", "pdi", "zeta_mv", "ee_pct", "evidence", "verified",
              "verification_notes", "source"):
        if c in cand:
            cand[c] = None
    return cand.drop_duplicates(subset=[c for c in ["polymer", "surfactant", "method", *num_cols] if c in cand])


NOVELTY_LIMIT = 2.0


def _novelty(pred: FormulationPredictor, data: pd.DataFrame, cand: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbour distance to real formulations, relative to their own typical spacing."""
    Xd = np.asarray(pred.featurizer.transform(data), dtype=float)
    Xc = np.asarray(pred.featurizer.transform(cand), dtype=float)
    mu, sd = np.nanmean(Xd, 0), np.nanstd(Xd, 0) + 1e-9
    Zd = np.nan_to_num((Xd - mu) / sd)
    Zc = np.nan_to_num((Xc - mu) / sd)
    idx = np.random.default_rng(0).choice(len(Zd), min(len(Zd), 2000), replace=False)
    Zs = Zd[idx]
    d_dd = np.sqrt(((Zs[:, None, :] - Zs[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d_dd, np.inf)
    typical = float(np.median(d_dd.min(1))) or 1.0
    nn_d, nn_i = np.empty(len(Zc)), np.empty(len(Zc), dtype=int)
    for s in range(0, len(Zc), 500):
        d = np.sqrt(((Zc[s:s + 500, None, :] - Zd[None, :, :]) ** 2).sum(-1))
        nn_i[s:s + 500] = d.argmin(1)
        nn_d[s:s + 500] = d.min(1)
    return nn_d / typical, nn_i


def suggest_formulations(predictor: FormulationPredictor, data: pd.DataFrame, spec: DesignSpec,
                         n_suggest: int = 10, n_candidates: int = 2000, seed: int = 0,
                         max_per_combo: int = 2) -> pd.DataFrame:
    if spec.objective not in predictor.models:
        raise ValueError(f"No trained model for objective '{spec.objective}'")
    for c in spec.constraints:
        if c not in predictor.models:
            raise ValueError(f"No trained model for constraint '{c}'")
    cand = generate_candidates(data, spec, n_candidates, seed).reset_index(drop=True)
    pred = predictor.predict(cand)
    obj = spec.objective
    mu, sd = pred[f"pred_{obj}"].to_numpy(), pred[f"std_{obj}"].to_numpy()

    observed = data[data[obj].notna()]
    feasible = observed
    for c, (lo, hi) in spec.constraints.items():
        if c in observed:
            m = observed[c].notna()
            if lo is not None:
                m &= observed[c] >= lo
            if hi is not None:
                m &= observed[c] <= hi
            feasible = feasible[m.reindex(feasible.index, fill_value=False)]
    ref = feasible[feasible["drug"] == spec.drug] if (feasible["drug"] == spec.drug).any() else feasible
    if len(ref):
        best = ref[obj].max() if spec.maximize else ref[obj].min()
    else:
        best = observed[obj].median()

    ei = expected_improvement(mu, sd, best, spec.maximize)
    p_ok = np.ones(len(cand))
    for c, (lo, hi) in spec.constraints.items():
        p_ok = p_ok * prob_within(pred[f"pred_{c}"].to_numpy(), pred[f"std_{c}"].to_numpy(), lo, hi)
    score = ei * p_ok

    res = pd.concat([cand, pred], axis=1)
    res["p_constraints"] = p_ok
    res["expected_improvement"] = ei
    res["acquisition"] = score
    novelty, nn = _novelty(predictor, data, cand)
    res["novelty"] = novelty
    res["outside_data"] = novelty > NOVELTY_LIMIT
    if "formulation_id" in data:
        res["nearest_known"] = data["formulation_id"].to_numpy()[nn]
    seen = set(map(tuple, data[["polymer", "surfactant", "method"]].astype(object).where(
        data[["polymer", "surfactant", "method"]].notna(), None).to_numpy().tolist()))
    res["new_combination"] = [
        (r.get("polymer"), r.get("surfactant"), r.get("method")) not in seen
        for r in cand[["polymer", "surfactant", "method"]].astype(object).where(
            cand[["polymer", "surfactant", "method"]].notna(), None).to_dict("records")]
    res["best_observed"] = best
    res = res.sort_values("acquisition", ascending=False)
    picked, combos = [], {}
    for i, r in res.iterrows():
        key = (r.get("polymer"), r.get("surfactant"), r.get("method"))
        if combos.get(key, 0) >= max_per_combo:
            continue
        combos[key] = combos.get(key, 0) + 1
        picked.append(i)
        if len(picked) >= n_suggest:
            break
    show = ["drug", "polymer", "surfactant", "method", *CONDITION_CATEGORICAL_COLUMNS,
            *[c for c in NUMERIC_INPUT_COLUMNS if c in res and res[c].notna().any()]]
    pred_cols = [c for c in pred.columns]
    return res.loc[picked, [c for c in show if c in res] + pred_cols +
                   [c for c in ["p_constraints", "expected_improvement", "acquisition", "novelty", "outside_data",
                    "new_combination", "nearest_known", "best_observed"] if c in res]
                   ].reset_index(drop=True)
