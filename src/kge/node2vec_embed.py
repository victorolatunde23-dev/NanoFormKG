"""Node2Vec embeddings via the ``node2vec`` package (optional)."""

from __future__ import annotations

import networkx as nx
import numpy as np

from ..utils import optional_import
from .store import EmbeddingStore


def node2vec_embeddings(g: nx.Graph, dim: int = 128, walk_length: int = 20, num_walks: int = 50,
                        p: float = 1.0, q: float = 1.0, workers: int = 1, seed: int = 42) -> EmbeddingStore:
    Node2Vec = optional_import("node2vec", "kge").Node2Vec
    ug = nx.Graph(g.to_undirected())
    n2v = Node2Vec(ug, dimensions=dim, walk_length=walk_length, num_walks=num_walks, p=p, q=q,
                   workers=workers, seed=seed, quiet=True)
    model = n2v.fit(window=10, min_count=1, seed=seed)
    vectors = {n: np.asarray(model.wv[str(n)], dtype=np.float32) for n in ug.nodes}
    return EmbeddingStore(vectors, method=f"node2vec-{dim}", dim=dim)
