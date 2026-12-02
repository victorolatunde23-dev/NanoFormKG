"""Container for entity embeddings with per-type views (drug_vector, polymer_vector, formulation_vector...)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class EmbeddingStore:
    vectors: dict[str, np.ndarray]
    method: str = "unknown"
    dim: int = 0
    metrics: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.dim and self.vectors:
            self.dim = len(next(iter(self.vectors.values())))

    def by_type(self, node_type: str) -> dict[str, np.ndarray]:
        """e.g. by_type('Drug') -> {'Curcumin': vec, ...} (type prefix stripped)."""
        prefix = f"{node_type}:"
        return {k[len(prefix):]: v for k, v in self.vectors.items() if k.startswith(prefix)}

    @property
    def drug_vector(self) -> dict[str, np.ndarray]:
        return self.by_type("Drug")

    @property
    def polymer_vector(self) -> dict[str, np.ndarray]:
        return self.by_type("Polymer")

    @property
    def formulation_vector(self) -> dict[str, np.ndarray]:
        return self.by_type("Formulation")

    def get(self, node_type: str, name: str | None) -> np.ndarray:
        """Vector for an entity, or zeros if unknown (keeps feature matrices rectangular)."""
        if name is None:
            return np.zeros(self.dim, dtype=np.float32)
        return self.vectors.get(f"{node_type}:{name}", np.zeros(self.dim, dtype=np.float32))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"vectors": self.vectors, "method": self.method, "dim": self.dim,
                         "metrics": self.metrics,
                         "drug_vector": self.drug_vector, "polymer_vector": self.polymer_vector,
                         "formulation_vector": self.formulation_vector}, fh)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EmbeddingStore":
        with open(path, "rb") as fh:
            d = pickle.load(fh)
        return cls(vectors=d["vectors"], method=d.get("method", "unknown"), dim=d.get("dim", 0),
                   metrics=d.get("metrics", {}))
