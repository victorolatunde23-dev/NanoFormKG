"""SYNTHETIC demo data. Not literature data.

Generates formulations with plausible, known relationships between inputs and outcomes, so every
stage of the pipeline (KG, KGE, fusion, CV, GNN, RAG, dashboard) can be exercised end-to-end before
real extracted data exists. Never report results on this data as findings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import FORMULATION_COLUMNS, Paper

# rough drug hydrophobicity (higher -> better EE in hydrophobic polymers)
DRUG_HYDRO = {"Curcumin": 0.9, "Paclitaxel": 1.0, "Docetaxel": 0.95, "Doxorubicin": 0.4, "Quercetin": 0.7,
              "Resveratrol": 0.75, "Tamoxifen": 0.9, "Dexamethasone": 0.6, "5-Fluorouracil": 0.1,
              "Insulin": 0.05, "Cisplatin": 0.15, "Methotrexate": 0.3}
POLY = {  # (base size nm, hydrophobic polymer?, zeta base mV)
    "PLGA": (170, 1.0, -22), "PLA": (190, 1.0, -18), "PCL": (210, 1.0, -15), "PLGA-PEG": (130, 0.8, -8),
    "Chitosan": (250, 0.1, 30), "Alginate": (300, 0.1, -35), "Albumin": (160, 0.4, -25),
}
SURF = {"PVA": -8, "Tween 80": -3, "Poloxamer 188": -5, "TPGS": -10, "Lecithin": 0, "None": 15}
METHOD = {"Nanoprecipitation": -40, "Emulsion-Solvent Evaporation": 20, "Double Emulsion": 50,
          "Ionic Gelation": 30, "Microfluidics": -60, "Desolvation": 10}
HYDROPHILIC_METHODS = {"Double Emulsion", "Ionic Gelation", "Desolvation"}


def make_synthetic_formulations(n: int = 400, n_papers: int = 40, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 1)  # process conditions; separate stream keeps older columns stable
    rows = []
    for i in range(n):
        drug = rng.choice(list(DRUG_HYDRO))
        poly = rng.choice(list(POLY))
        if poly in ("Chitosan", "Alginate"):
            method = "Ionic Gelation"
        elif poly == "Albumin":
            method = "Desolvation"
        else:
            method = rng.choice(["Nanoprecipitation", "Emulsion-Solvent Evaporation", "Double Emulsion", "Microfluidics"])
        surf = rng.choice(list(SURF)) if method != "Ionic Gelation" else rng.choice(["Tween 80", "None"])
        drug_mg = float(rng.choice([1, 2, 5, 10, 20]))
        poly_mg = float(rng.choice([10, 20, 50, 100, 200]))
        surf_pct = float(rng.choice([0.5, 1, 2])) if surf != "None" else 0.0
        son = float(rng.choice([0, 1, 2, 5, 10]))
        rpm = float(rng.choice([300, 500, 800, 1000]))
        base, hyd_poly, zeta0 = POLY[poly]
        size = base + METHOD[method] + 0.35 * poly_mg - 6 * son - 0.02 * rpm + 8 * surf_pct * (surf == "None")
        size = max(40.0, size * rng.lognormal(0, 0.08))
        pdi = float(np.clip(0.08 + 0.04 * (surf == "None") + 0.0004 * poly_mg - 0.008 * son
                            + (0.05 if method == "Double Emulsion" else 0) + rng.normal(0, 0.03), 0.03, 0.9))
        zeta = zeta0 + SURF[surf] * (0.3 if zeta0 > 0 else 1) + rng.normal(0, 3)
        match = DRUG_HYDRO[drug] * hyd_poly + (1 - DRUG_HYDRO[drug]) * (1 - hyd_poly) * 0.8
        if method in HYDROPHILIC_METHODS and DRUG_HYDRO[drug] < 0.5:
            match += 0.25
        ee = float(np.clip(25 + 60 * match + 0.08 * poly_mg / max(drug_mg, 1) * 5 - 0.6 * drug_mg + rng.normal(0, 5), 3, 99))
        cond = {}
        if poly in ("PLGA", "PLA", "PCL", "PLGA-PEG"):
            cond["polymer_mw_kda"] = float(rng2.choice([10, 20, 30, 50, 80]))
            cond["polymer_end_group"] = str(rng2.choice(["Acid", "Ester"]))
            if poly in ("PLGA", "PLGA-PEG"):
                cond["la_pct"] = float(rng2.choice([50, 65, 75, 85]))
            if method in ("Nanoprecipitation", "Microfluidics"):
                cond["organic_solvent"] = str(rng2.choice(["Acetone", "Acetonitrile", "THF"]))
                cond["organic_aqueous_ratio"] = float(rng2.choice([0.1, 0.2, 0.33, 0.5]))
            else:
                cond["organic_solvent"] = str(rng2.choice(["Dichloromethane", "Ethyl Acetate", "Chloroform"]))
                cond["organic_aqueous_ratio"] = float(rng2.choice([0.1, 0.2, 0.25]))
            size += 0.9 * cond["polymer_mw_kda"] + 60 * cond["organic_aqueous_ratio"]
            ee = float(np.clip(ee + 0.12 * (cond.get("la_pct", 50) - 50)
                               + (4 if cond["polymer_end_group"] == "Ester" else 0) * DRUG_HYDRO[drug], 3, 99))
        rows.append({**cond, "drug_polymer_ratio": drug_mg / poly_mg, "formulation_id": f"SYN{i:04d}", "paper_id": f"SYNPAPER{int(rng.integers(n_papers)):03d}",
                     "drug": drug, "polymer": poly, "surfactant": None if surf == "None" else surf,
                     "method": method, "drug_conc_mg": drug_mg, "polymer_conc_mg": poly_mg,
                     "surfactant_conc_pct": surf_pct, "sonication_time_min": son, "ph": 7.0,
                     "temperature_c": 25.0, "mixing_rate_rpm": rpm, "size_nm": round(size, 1),
                     "pdi": round(pdi, 3), "zeta_mv": round(float(zeta), 1), "ee_pct": round(ee, 1),
                     "drug_loading_pct": round(ee * drug_mg / (drug_mg + poly_mg), 2), "source": "synthetic"})
    df = pd.DataFrame(rows).reindex(columns=FORMULATION_COLUMNS)
    # sprinkle missing values like real extracted data
    for col in ["pdi", "zeta_mv", "ee_pct", "sonication_time_min", "mixing_rate_rpm"]:
        df.loc[rng.random(len(df)) < 0.1, col] = np.nan
    return df


def make_synthetic_papers(df: pd.DataFrame) -> list[Paper]:
    """One short synthetic 'paper' per paper_id summarising its formulations (for RAG demos)."""
    papers = []
    for pid, g in df.groupby("paper_id"):
        r = g.iloc[0]
        sents = []
        for _, x in g.head(4).iterrows():
            s = (f"{x['drug']}-loaded {x['polymer']} nanoparticles were prepared by {str(x['method']).lower()}"
                 + (f" using {x['surfactant']} as stabilizer" if isinstance(x['surfactant'], str) else "")
                 + f". The particle size was {x['size_nm']} nm")
            if pd.notna(x["pdi"]):
                s += f" with a PDI of {x['pdi']}"
            if pd.notna(x["zeta_mv"]):
                s += f", zeta potential of {x['zeta_mv']} mV"
            if pd.notna(x["ee_pct"]):
                s += f" and encapsulation efficiency of {x['ee_pct']}%"
            sents.append(s + ".")
        papers.append(Paper(paper_id=pid, title=f"[SYNTHETIC] {r['drug']}-loaded {r['polymer']} nanoparticles",
                            abstract=" ".join(sents[:2]), full_text=" ".join(sents)))
    return papers
