"""Domain dictionaries for nanoparticle formulation NER and normalisation.

Each entry maps a canonical name to its synonyms (matched case-insensitively on word boundaries).
Extend these freely; they also drive table header and entity normalisation.
"""

from __future__ import annotations

import re
from functools import cache

DRUGS: dict[str, list[str]] = {
    "Curcumin": ["curcumin", "diferuloylmethane"],
    "Doxorubicin": ["doxorubicin", "dox", "adriamycin", "doxorubicin hydrochloride"],
    "Paclitaxel": ["paclitaxel", "ptx", "taxol"],
    "Docetaxel": ["docetaxel", "dtx"],
    "Insulin": ["insulin"],
    "Cisplatin": ["cisplatin"],
    "5-Fluorouracil": ["5-fluorouracil", "5-fu", "fluorouracil"],
    "Rifampicin": ["rifampicin", "rifampin"],
    "Quercetin": ["quercetin"],
    "Resveratrol": ["resveratrol"],
    "Tamoxifen": ["tamoxifen"],
    "Dexamethasone": ["dexamethasone"],
    "Ibuprofen": ["ibuprofen"],
    "Methotrexate": ["methotrexate", "mtx"],
    "Gemcitabine": ["gemcitabine"],
    "Camptothecin": ["camptothecin"],
    "Bovine Serum Albumin": ["bovine serum albumin", "bsa"],
}

POLYMERS: dict[str, list[str]] = {
    "PLGA": ["plga", "poly(lactic-co-glycolic acid)", "poly(lactide-co-glycolide)", "poly(d,l-lactide-co-glycolide)"],
    "PLA": ["pla", "poly(lactic acid)", "polylactide"],
    "PEG": ["peg", "polyethylene glycol", "poly(ethylene glycol)"],
    "PLGA-PEG": ["plga-peg", "peg-plga", "pegylated plga"],
    "PCL": ["pcl", "polycaprolactone", "poly(ε-caprolactone)", "poly(epsilon-caprolactone)"],
    "Chitosan": ["chitosan", "cs"],
    "Alginate": ["alginate", "sodium alginate"],
    "Gelatin": ["gelatin"],
    "Albumin": ["albumin", "human serum albumin", "hsa"],
    "Eudragit": ["eudragit"],
    "PBCA": ["pbca", "poly(butyl cyanoacrylate)"],
}

SURFACTANTS: dict[str, list[str]] = {
    "PVA": ["pva", "poly(vinyl alcohol)", "polyvinyl alcohol"],
    "Tween 80": ["tween 80", "tween-80", "polysorbate 80"],
    "Tween 20": ["tween 20", "tween-20", "polysorbate 20"],
    "Poloxamer 188": ["poloxamer 188", "pluronic f68", "pluronic f-68", "f68"],
    "Poloxamer 407": ["poloxamer 407", "pluronic f127", "pluronic f-127", "f127"],
    "TPGS": ["tpgs", "vitamin e tpgs", "d-α-tocopheryl polyethylene glycol succinate"],
    "Span 80": ["span 80", "span-80"],
    "Sodium Cholate": ["sodium cholate"],
    "Lecithin": ["lecithin", "soy lecithin"],
    "SDS": ["sds", "sodium dodecyl sulfate"],
    "DMAB": ["dmab", "didodecyldimethylammonium bromide"],
}

METHODS: dict[str, list[str]] = {
    "Nanoprecipitation": ["nanoprecipitation", "solvent displacement", "flash nanoprecipitation"],
    "Emulsion-Solvent Evaporation": ["emulsion solvent evaporation", "emulsion-solvent evaporation",
                                     "single emulsion", "o/w emulsion", "solvent evaporation"],
    "Double Emulsion": ["double emulsion", "w/o/w", "water-in-oil-in-water"],
    "Ionic Gelation": ["ionic gelation", "ionotropic gelation"],
    "Microfluidics": ["microfluidic", "microfluidics", "microfluidic mixing"],
    "Salting Out": ["salting out", "salting-out"],
    "Emulsion Diffusion": ["emulsion diffusion", "emulsification-diffusion"],
    "Spray Drying": ["spray drying", "spray-drying"],
    "Thin Film Hydration": ["thin film hydration", "thin-film hydration"],
    "Desolvation": ["desolvation"],
}

PROPERTIES: dict[str, list[str]] = {
    "Particle Size": ["particle size", "hydrodynamic diameter", "mean diameter", "z-average", "z-ave", "size"],
    "PDI": ["pdi", "polydispersity index", "polydispersity"],
    "Zeta Potential": ["zeta potential", "ζ-potential", "zeta", "ζ potential", "surface charge"],
    "Encapsulation Efficiency": ["encapsulation efficiency", "entrapment efficiency", "ee", "ee%"],
    "Drug Loading": ["drug loading", "loading capacity", "dl", "dl%"],
}

PROCESS_VARS: dict[str, list[str]] = {
    "Sonication Time": ["sonication time", "sonication", "ultrasonication"],
    "pH": ["ph"],
    "Temperature": ["temperature"],
    "Mixing Rate": ["mixing rate", "stirring rate", "stirring speed", "flow rate ratio", "rpm"],
}

SOLVENTS: dict[str, list[str]] = {
    "Acetone": ["acetone"],
    "Dichloromethane": ["dichloromethane", "dcm", "methylene chloride"],
    "Ethyl Acetate": ["ethyl acetate", "etoac"],
    "Chloroform": ["chloroform"],
    "Acetonitrile": ["acetonitrile", "acn"],
    "DMSO": ["dmso", "dimethyl sulfoxide", "dimethyl sulphoxide"],
    "Ethanol": ["ethanol", "etoh"],
    "Methanol": ["methanol", "meoh"],
    "THF": ["thf", "tetrahydrofuran"],
    "DMF": ["dmf", "dimethylformamide", "n,n-dimethylformamide"],
}

END_GROUPS: dict[str, list[str]] = {
    "Acid": ["acid-terminated", "acid terminated", "carboxylic acid end", "carboxyl-terminated", "cooh-terminated",
             "acid end group", "acid end-capped", "uncapped"],
    "Ester": ["ester-terminated", "ester terminated", "ester end group", "ester end-capped", "end-capped",
              "lauryl ester", "methyl ester end"],
}

LEXICONS: dict[str, dict[str, list[str]]] = {
    "DRUG": DRUGS,
    "POLYMER": POLYMERS,
    "SURFACTANT": SURFACTANTS,
    "METHOD": METHODS,
    "PROPERTY": PROPERTIES,
    "PROCESS_VAR": PROCESS_VARS,
    "SOLVENT": SOLVENTS,
    "END_GROUP": END_GROUPS,
}

# Short ambiguous abbreviations that must appear in their exact case to count.
CASE_SENSITIVE = {"cs", "dl", "ee", "dox", "ptx", "dtx", "mtx", "pla", "peg", "pva", "sds", "f68", "f127", "bsa", "hsa",
                  "dcm", "acn", "thf", "dmf", "dmso", "etoh", "meoh", "etoac"}


@cache
def _compiled() -> list[tuple[re.Pattern, str, str]]:
    patterns = []
    for label, lex in LEXICONS.items():
        for canonical, synonyms in lex.items():
            for syn in sorted(set(synonyms + [canonical.lower()]), key=len, reverse=True):
                flags = 0 if syn in CASE_SENSITIVE else re.IGNORECASE
                text = syn.upper() if syn in CASE_SENSITIVE else syn
                pat = re.compile(r"(?<![\w-])" + re.escape(text) + r"(?![\w])", flags)
                patterns.append((pat, label, canonical))
    # longest surface forms first so "PLGA-PEG" wins over "PLGA"
    patterns.sort(key=lambda t: len(t[0].pattern), reverse=True)
    return patterns


def lexicon_patterns() -> list[tuple[re.Pattern, str, str]]:
    return _compiled()


def normalize(name: str | None, label: str | None = None) -> str | None:
    """Map a surface form to its canonical name (or return it title-stripped if unknown)."""
    if name is None:
        return None
    s = str(name).strip()
    if not s or s.lower() in {"nan", "none", "-", "—", "n/a", "na"}:
        return None
    low = s.lower()
    lexes = [LEXICONS[label]] if label in LEXICONS else list(LEXICONS.values())
    for lex in lexes:
        for canonical, syns in lex.items():
            if low == canonical.lower() or low in syns:
                return canonical
    return s
