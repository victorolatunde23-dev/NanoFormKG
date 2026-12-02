"""Formulation tokenizer.

A formulation becomes a token sequence such as
    [CLS] [Doxorubicin] [PLGA] [PVA] [Nanoprecipitation] [DrugConc=5mg] [PolymerConc=20mg] ... [SEP]
Numeric variables are discretised into bins so they share a vocabulary with categorical tokens.
"""

from __future__ import annotations

import math
import random

import pandas as pd

SPECIAL = ["[PAD]", "[CLS]", "[SEP]", "[MASK]", "[UNK]"]
CATEGORICAL = ["drug", "polymer", "surfactant", "method"]
NUMERIC = {  # column -> (token prefix, bin edges, unit)
    "drug_conc_mg": ("DrugConc", [0, 1, 2, 5, 10, 20, 50, math.inf], "mg"),
    "polymer_conc_mg": ("PolymerConc", [0, 10, 20, 50, 100, 200, math.inf], "mg"),
    "surfactant_conc_pct": ("SurfConc", [0, 0.5, 1, 2, 5, math.inf], "%"),
    "sonication_time_min": ("Sonication", [0, 1, 2, 5, 10, math.inf], "min"),
    "size_nm": ("Size", [0, 100, 150, 200, 300, 500, math.inf], "nm"),
    "pdi": ("PDI", [0, 0.1, 0.2, 0.3, 0.5, math.inf], ""),
    "zeta_mv": ("Zeta", [-math.inf, -30, -10, 10, 30, math.inf], "mV"),
    "ee_pct": ("EE", [0, 50, 70, 85, math.inf], "%"),
}


def _bin(prefix: str, edges: list[float], unit: str, v: float) -> str:
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= v < hi:
            if math.isinf(hi):
                return f"[{prefix}>={lo:g}{unit}]"
            if math.isinf(lo):
                return f"[{prefix}<{hi:g}{unit}]"
            return f"[{prefix}={lo:g}-{hi:g}{unit}]"
    return "[UNK]"


class FormulationTokenizer:
    def __init__(self):
        self.vocab: dict[str, int] = {t: i for i, t in enumerate(SPECIAL)}

    def tokenize(self, rec: dict) -> list[str]:
        toks = ["[CLS]"]
        for c in CATEGORICAL:
            v = rec.get(c)
            if isinstance(v, str) and v:
                toks.append(f"[{v}]")
        for c, (prefix, edges, unit) in NUMERIC.items():
            v = rec.get(c)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                toks.append(_bin(prefix, edges, unit, float(v)))
        return toks + ["[SEP]"]

    def fit(self, df: pd.DataFrame) -> "FormulationTokenizer":
        for rec in df.to_dict("records"):
            for t in self.tokenize(rec):
                self.vocab.setdefault(t, len(self.vocab))
        return self

    def encode(self, rec: dict, max_len: int = 32) -> list[int]:
        ids = [self.vocab.get(t, self.vocab["[UNK]"]) for t in self.tokenize(rec)][:max_len]
        return ids + [self.vocab["[PAD]"]] * (max_len - len(ids))


def mask_tokens(ids: list[int], vocab: dict[str, int], prob: float = 0.15, seed: int | None = None) -> tuple[list[int], list[int]]:
    """BERT-style masking. Returns ``(inputs, labels)``; labels are -100 where not masked."""
    rng = random.Random(seed)
    special = {vocab[t] for t in SPECIAL}
    inputs, labels = list(ids), [-100] * len(ids)
    candidates = [i for i, t in enumerate(ids) if t not in special]
    if not candidates:
        return inputs, labels
    chosen = [i for i in candidates if rng.random() < prob] or [rng.choice(candidates)]
    for i in chosen:
        labels[i] = ids[i]
        r = rng.random()
        if r < 0.8:
            inputs[i] = vocab["[MASK]"]
        elif r < 0.9:
            inputs[i] = rng.randrange(len(SPECIAL), len(vocab))
    return inputs, labels
