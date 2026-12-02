"""Stage 5: knowledge graph embeddings (PyKEEN TransE/RotatE/ComplEx, Node2Vec, spectral fallback)."""

from .spectral import spectral_embeddings
from .store import EmbeddingStore

__all__ = ["EmbeddingStore", "spectral_embeddings"]
