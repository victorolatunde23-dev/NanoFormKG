"""Stage 5: knowledge graph embeddings (PyKEEN TransE/RotatE/ComplEx, Node2Vec, spectral fallback)."""

from .store import EmbeddingStore
from .spectral import spectral_embeddings

__all__ = ["EmbeddingStore", "spectral_embeddings"]
