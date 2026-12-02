"""ChemBERTa embeddings (768-d) for drugs and excipients, with an offline fallback.

Backends:
  * ``chemberta`` - seyonec/ChemBERTa-zinc-base-v1 via transformers, mean-pooled last hidden state.
  * ``morgan``    - RDKit Morgan fingerprint (2048 bits), if RDKit is installed.
  * ``hashed``    - hashed SMILES character n-grams (no dependencies); used for tests / offline runs.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from ..utils import get_logger, has_module, optional_import
from .smiles import SmilesResolver

log = get_logger(__name__)


def hashed_ngram_embedding(smiles: str, dim: int = 768, n: tuple[int, ...] = (1, 2, 3)) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for k in n:
        for i in range(len(smiles) - k + 1):
            h = int(hashlib.md5(smiles[i:i + k].encode()).hexdigest(), 16)
            vec[h % dim] += 1.0 if (h >> 64) & 1 else -1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


class ChemicalEmbedder:
    def __init__(self, backend: str = "auto", model_name: str = "seyonec/ChemBERTa-zinc-base-v1",
                 resolver: SmilesResolver | None = None, device: str = "cpu"):
        if backend == "auto":
            backend = "chemberta" if has_module("transformers") and has_module("torch") else "hashed"
        self.backend = backend
        self.model_name = model_name
        self.resolver = resolver or SmilesResolver(use_pubchem=False)
        self.device = device
        self._tok = self._model = None

    @property
    def dim(self) -> int:
        return {"chemberta": 768, "morgan": 2048, "hashed": 768}[self.backend]

    def _load(self):
        if self._model is None:
            transformers = optional_import("transformers", "chem")
            self._tok = transformers.AutoTokenizer.from_pretrained(self.model_name)
            self._model = transformers.AutoModel.from_pretrained(self.model_name).to(self.device).eval()

    def embed_smiles(self, smiles_list: list[str], batch_size: int = 16) -> np.ndarray:
        if self.backend == "hashed":
            return np.stack([hashed_ngram_embedding(s) for s in smiles_list])
        if self.backend == "morgan":
            Chem = optional_import("rdkit.Chem", "chem")
            AllChem = optional_import("rdkit.Chem.AllChem", "chem")
            out = []
            for s in smiles_list:
                mol = Chem.MolFromSmiles(s)
                fp = np.zeros(2048, dtype=np.float32)
                if mol is not None:
                    bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                    fp[list(bv.GetOnBits())] = 1.0
                out.append(fp)
            return np.stack(out)
        torch = optional_import("torch", "chem")
        self._load()
        outs = []
        with torch.no_grad():
            for i in range(0, len(smiles_list), batch_size):
                batch = self._tok(smiles_list[i:i + batch_size], padding=True, truncation=True,
                                  max_length=512, return_tensors="pt").to(self.device)
                hidden = self._model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                outs.append(((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy())
        return np.concatenate(outs).astype(np.float32)

    def embed_names(self, names) -> dict[str, np.ndarray]:
        """Name -> SMILES -> embedding. Names without SMILES are skipped (logged)."""
        smiles = self.resolver.resolve_many(sorted(set(n for n in names if n)))
        missing = [n for n, s in smiles.items() if not s]
        if missing:
            log.warning("No SMILES for %d names: %s", len(missing), ", ".join(missing[:10]))
        ok = {n: s for n, s in smiles.items() if s}
        if not ok:
            return {}
        vecs = self.embed_smiles(list(ok.values()))
        return {n: vecs[i] for i, n in enumerate(ok)}


def save_embeddings(emb: dict[str, np.ndarray], path: str | Path) -> Path:
    """Save as drug_embeddings.pkl-style dict {name: vector}."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(emb, fh)
    return path


def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as fh:
        return pickle.load(fh)
