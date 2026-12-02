"""Dependency-free structural embedding (truncated SVD of the normalised adjacency matrix).

Used as a fallback/baseline when PyKEEN or node2vec are not installed, and in tests.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.sparse import identity
from scipy.sparse.linalg import svds

from .store import EmbeddingStore


def spectral_embeddings(g: nx.Graph, dim: int = 64, seed: int = 0) -> EmbeddingStore:
    ug = nx.Graph(g.to_undirected()) if g.is_directed() or g.is_multigraph() else g
    nodes = list(ug.nodes)
    A = nx.to_scipy_sparse_array(ug, nodelist=nodes, dtype=float, format="csr")
    A = A + identity(len(nodes), format="csr")
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    An = A.multiply(dinv[:, None]).multiply(dinv[None, :]).tocsr()
    k = max(1, min(dim, len(nodes) - 2))
    rng = np.random.default_rng(seed)
    u, s, _ = svds(An, k=k, v0=rng.standard_normal(len(nodes)))
    emb = u * np.sqrt(s)
    if k < dim:
        emb = np.hstack([emb, np.zeros((len(nodes), dim - k))])
    return EmbeddingStore({n: emb[i].astype(np.float32) for i, n in enumerate(nodes)}, method="spectral", dim=dim)
