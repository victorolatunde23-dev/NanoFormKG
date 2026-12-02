"""Stage 6: chemical embeddings (name -> SMILES -> ChemBERTa vector)."""

from .smiles import SmilesResolver
from .embeddings import ChemicalEmbedder

__all__ = ["SmilesResolver", "ChemicalEmbedder"]
