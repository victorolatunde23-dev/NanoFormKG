"""Drug descriptors used as formulation features (currently lipophilicity, logP).

Source order: RDKit Crippen logP from the drug's SMILES (offline, consistent) -> PubChem XLogP3
(network, cached) -> missing. Install RDKit (``pip install rdkit``) for full offline coverage.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

from ..utils import get_logger, has_module
from .smiles import SmilesResolver

log = get_logger(__name__)


def rdkit_logp(smiles: str) -> float | None:
    if not has_module("rdkit"):
        return None
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    return float(Crippen.MolLogP(mol)) if mol is not None else None


def pubchem_xlogp(name: str, timeout: float = 15) -> float | None:
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(name)}/property/XLogP/JSON"
    try:
        r = requests.get(url, timeout=timeout)
        if r.ok:
            v = r.json()["PropertyTable"]["Properties"][0].get("XLogP")
            return float(v) if v is not None else None
    except (requests.RequestException, KeyError, IndexError, ValueError):
        pass
    return None


class LogPResolver:
    def __init__(self, smiles: SmilesResolver | None = None, use_pubchem: bool = False,
                 cache_path: str | Path | None = None):
        self.smiles = smiles or SmilesResolver(use_pubchem=use_pubchem)
        self.use_pubchem = use_pubchem
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache: dict[str, float | None] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text())

    def logp(self, name: str) -> float | None:
        if name in self.cache:
            return self.cache[name]
        smi = self.smiles.resolve(name)
        v = rdkit_logp(smi) if smi else None
        if v is None and self.use_pubchem:
            v = pubchem_xlogp(name)
        self.cache[name] = v
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1))
        return v


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def enrich_formulations(df: pd.DataFrame, logp: LogPResolver | None = None) -> pd.DataFrame:
    """Fill derived variables: ``drug_polymer_ratio`` from the two amounts, ``drug_logp`` from the drug.

    Values already present (e.g. extracted from the paper) are kept.
    """
    df = df.copy()
    for col in ("drug_polymer_ratio", "drug_logp", "drug_conc_mg", "polymer_conc_mg"):
        if col not in df:
            df[col] = float("nan")
    ratio = df["drug_conc_mg"] / df["polymer_conc_mg"].where(df["polymer_conc_mg"] > 0)
    df["drug_polymer_ratio"] = df["drug_polymer_ratio"].where(df["drug_polymer_ratio"].notna(), ratio)
    if logp is not None and "drug" in df:
        values = {d: logp.logp(d) for d in df["drug"].dropna().unique()}
        missing = sorted(d for d, v in values.items() if v is None)
        if missing:
            log.info("No logP for %d drugs (install rdkit or enable chemistry.use_pubchem): %s",
                     len(missing), ", ".join(missing[:8]))
        filled = df["drug"].map(values)
        df["drug_logp"] = df["drug_logp"].where(df["drug_logp"].notna(), filled)
    return df
