"""Stage 6: chemical embeddings (name -> SMILES -> ChemBERTa vector)."""

from .embeddings import ChemicalEmbedder
from .smiles import SmilesResolver

__all__ = ["ChemicalEmbedder", "SmilesResolver"]
