"""Canonical data records shared across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Canonical formulation columns (Stage 3 target schema).
CATEGORICAL_COLUMNS = ["drug", "polymer", "surfactant", "method"]
# Process/material variables known to drive size and EE (one-hot encoded in fusion features).
CONDITION_CATEGORICAL_COLUMNS = ["organic_solvent", "polymer_end_group"]
NUMERIC_INPUT_COLUMNS = ["drug_conc_mg", "polymer_conc_mg", "surfactant_conc_pct",
                         "sonication_time_min", "ph", "temperature_c", "mixing_rate_rpm",
                         "polymer_mw_kda",          # polymer molecular weight
                         "la_pct",                  # lactide % of PLGA (50 for 50:50, 75 for 75:25)
                         "drug_polymer_ratio",      # w/w; derived from the two amounts when missing
                         "organic_aqueous_ratio",   # v/v organic : aqueous phase
                         "drug_logp"]               # drug lipophilicity (RDKit / PubChem / local table)
TARGET_COLUMNS = ["size_nm", "pdi", "zeta_mv", "ee_pct"]
PROVENANCE_COLUMNS = ["evidence", "verified", "verification_notes", "grounding_flags", "judge_decision",
                      "judge_rationale"]
FORMULATION_COLUMNS = ["formulation_id", "paper_id", *CATEGORICAL_COLUMNS, *CONDITION_CATEGORICAL_COLUMNS,
                       *NUMERIC_INPUT_COLUMNS, *TARGET_COLUMNS, "drug_loading_pct", "source",
                       *PROVENANCE_COLUMNS]


@dataclass
class Paper:
    paper_id: str
    title: str = ""
    abstract: str = ""
    full_text: str = ""
    doi: str | None = None
    year: int | None = None
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Entity:
    text: str
    label: str            # DRUG, POLYMER, SURFACTANT, METHOD, PROPERTY, PROCESS_VAR
    start: int = -1
    end: int = -1
    normalized: str | None = None
    source: str = "rules"
    score: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Formulation:
    """One nanoparticle formulation with its inputs and measured outcomes."""

    formulation_id: str
    paper_id: str | None = None
    drug: str | None = None
    polymer: str | None = None
    surfactant: str | None = None
    method: str | None = None
    drug_conc_mg: float | None = None
    polymer_conc_mg: float | None = None
    surfactant_conc_pct: float | None = None
    sonication_time_min: float | None = None
    ph: float | None = None
    temperature_c: float | None = None
    mixing_rate_rpm: float | None = None
    organic_solvent: str | None = None
    polymer_end_group: str | None = None
    polymer_mw_kda: float | None = None
    la_pct: float | None = None
    drug_polymer_ratio: float | None = None
    organic_aqueous_ratio: float | None = None
    drug_logp: float | None = None
    size_nm: float | None = None
    pdi: float | None = None
    zeta_mv: float | None = None
    ee_pct: float | None = None
    drug_loading_pct: float | None = None
    source: str = "unknown"   # table | text | llm | synthetic | manual
    evidence: str | None = None   # quote(s) from the paper supporting the values (LLM extraction)
    verified: bool | None = None  # True when every extracted number was found in the source text
    verification_notes: str | None = None  # which values could not be found in the source
    grounding_flags: str | None = None     # facts the evidence grounder could not support (field:status)
    judge_decision: str | None = None      # accept | revise | unjudged (rejected rows are dropped)
    judge_rationale: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Formulation:
        known = {k: d.get(k) for k in cls.__dataclass_fields__ if k in d}
        known.setdefault("formulation_id", str(d.get("formulation_id", "")))
        return cls(**known)
