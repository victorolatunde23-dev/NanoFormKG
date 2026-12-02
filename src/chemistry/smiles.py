"""Resolve drug / excipient names to SMILES.

Order: local table (curated, offline) -> on-disk cache -> PubChem PUG REST (optional, network).
The local table is a convenience for offline runs; verify entries against PubChem before publishing.
Polymers have no single SMILES; we use a representative repeat unit / oligomer so they can still be
embedded by a SMILES language model.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import requests

from ..utils import get_logger

log = get_logger(__name__)

LOCAL_SMILES: dict[str, str] = {
    # drugs
    "Curcumin": "COC1=C(C=CC(=C1)/C=C/C(=O)CC(=O)/C=C/C2=CC(=C(C=C2)O)OC)O",
    "Doxorubicin": "CC1C(C(CC(O1)OC2CC(CC3=C2C(=C4C(=C3O)C(=O)C5=C(C4=O)C(=CC=C5)OC)O)(C(=O)CO)O)N)O",
    "Paclitaxel": "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)OC(=O)C",
    "Docetaxel": "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)NC(=O)OC(C)(C)C)O)O)OC(=O)C6=CC=CC=C6)(CO4)OC(=O)C)O)C)O",
    "Cisplatin": "N.N.Cl[Pt]Cl",
    "5-Fluorouracil": "C1=C(C(=O)NC(=O)N1)F",
    "Quercetin": "C1=CC(=C(C=C1C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O)O)O",
    "Resveratrol": "C1=CC(=CC=C1/C=C/C2=CC(=CC(=C2)O)O)O",
    "Tamoxifen": "CC/C(=C(\\C1=CC=CC=C1)/C2=CC=C(C=C2)OCCN(C)C)/C3=CC=CC=C3",
    "Dexamethasone": "CC1CC2C3CCC4=CC(=O)C=CC4(C3(C(CC2(C1(C(=O)CO)O)C)O)F)C",
    "Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "Methotrexate": "CN(CC1=CN=C2C(=N1)C(=NC(=N2)N)N)C3=CC=C(C=C3)C(=O)NC(CCC(=O)O)C(=O)O",
    "Gemcitabine": "C1=CN(C(=O)N=C1N)C2C(C(C(O2)CO)O)(F)F",
    "Rifampicin": "CC1C=CC=C(C(=O)NC2=C(C(=C3C(=C2O)C(=C(C4=C3C(=O)C(O4)(OC=CC(C(C(C(C(C(C1O)C)O)C)OC(=O)C)C)OC)C)C)O)O)C=NN5CCN(CC5)C)C",
    "Camptothecin": "CCC1(C2=C(COC1=O)C(=O)N3CC4=CC5=CC=CC=C5N=C4C3=C2)O",
    # polymers (repeat-unit / short oligomer representations)
    "PLGA": "CC(C(=O)OCC(=O)O)O",
    "PLA": "CC(C(=O)OC(C)C(=O)O)O",
    "PEG": "OCCOCCOCCOCCO",
    "PLGA-PEG": "CC(C(=O)OCC(=O)OCCOCCOCCO)O",
    "PCL": "O=C(O)CCCCCOC(=O)CCCCCO",
    "Chitosan": "CC(=O)NC1C(O)OC(CO)C(OC2OC(CO)C(O)C(O)C2N)C1O",
    "Alginate": "OC1OC(C(O)C(O)C1O)C(=O)O",
    "Gelatin": "NCC(=O)N1CCCC1C(=O)N1CC(O)CC1C(=O)O",
    "Eudragit": "CCOC(=O)C(C)CC(C)(C)C(=O)OC",
    "PBCA": "CCCCOC(=O)C(C#N)CC(C#N)C(=O)OCCCC",
    # surfactants
    "PVA": "CC(O)CC(O)CC(O)C",
    "Tween 80": "CCCCCCCCC=CCCCCCCCC(=O)OCCOCC(C1C(C(CO1)OCCO)OCCO)OCCO",
    "Tween 20": "CCCCCCCCCCCC(=O)OCCOCC(C1C(C(CO1)OCCO)OCCO)OCCO",
    "Poloxamer 188": "CC(COCCOCCO)OCC(C)OCCOCCO",
    "Poloxamer 407": "CC(COCCOCCOCCO)OCC(C)OCC(C)OCCOCCOCCO",
    "TPGS": "CC1=C(C2=C(CCC(O2)(C)CCCC(C)CCCC(C)CCCC(C)C)C(=C1OC(=O)CCC(=O)OCCOCCOCCO)C)C",
    "Span 80": "CCCCCCCCC=CCCCCCCCC(=O)OCC(C1C(C(CO1)O)O)O",
    "Sodium Cholate": "CC(CCC(=O)[O-])C1CCC2C1(C(CC3C2C(CC4C3(CCC(C4)O)C)O)O)C.[Na+]",
    "SDS": "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]",
    "DMAB": "CCCCCCCCCCCC[N+](C)(C)CCCCCCCCCCCC.[Br-]",
}


class SmilesResolver:
    def __init__(self, cache_path: str | Path | None = None, use_pubchem: bool = True, timeout: float = 15):
        self.cache_path = Path(cache_path) if cache_path else None
        self.use_pubchem = use_pubchem
        self.timeout = timeout
        self.cache: dict[str, str | None] = {}
        if self.cache_path and self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text())

    def _pubchem(self, name: str) -> str | None:
        url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
               f"{quote(name)}/property/IsomericSMILES,CanonicalSMILES/JSON")
        try:
            r = requests.get(url, timeout=self.timeout)
            if not r.ok:
                return None
            props = r.json()["PropertyTable"]["Properties"][0]
            return props.get("IsomericSMILES") or props.get("CanonicalSMILES") or props.get("SMILES")
        except (requests.RequestException, KeyError, IndexError, ValueError) as exc:
            log.debug("PubChem lookup failed for %s: %s", name, exc)
            return None

    def resolve(self, name: str) -> str | None:
        if name in LOCAL_SMILES:
            return LOCAL_SMILES[name]
        if name in self.cache:
            return self.cache[name]
        smi = self._pubchem(name) if self.use_pubchem else None
        self.cache[name] = smi
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=1))
        return smi

    def resolve_many(self, names) -> dict[str, str | None]:
        return {n: self.resolve(n) for n in names if n}
