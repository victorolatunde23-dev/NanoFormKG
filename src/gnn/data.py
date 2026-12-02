"""Convert the NetworkX KG into a homogeneous PyTorch Geometric graph."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from ..graph.builder import NODE_TYPES
from ..kge.store import EmbeddingStore
from ..utils import optional_import


@dataclass
class GraphTensors:
    data: object                 # torch_geometric.data.Data
    node_index: dict[str, int]
    index_node: list[str]
    node_types: list[str]


def to_pyg(g: nx.MultiDiGraph, features: EmbeddingStore | None = None,
           chem_embeddings: dict[str, np.ndarray] | None = None) -> GraphTensors:
    """Node features = one-hot node type [+ KGE/structural vector] [+ chemical embedding]. Edges undirected."""
    torch = optional_import("torch", "gnn")
    Data = optional_import("torch_geometric.data", "gnn").Data
    nodes = list(g.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    types = [g.nodes[n].get("type", "Unknown") for n in nodes]
    blocks = [np.array([[1.0 if t == T else 0.0 for T in NODE_TYPES] for t in types], dtype=np.float32)]
    if features is not None:
        blocks.append(np.stack([features.vectors.get(n, np.zeros(features.dim, np.float32)) for n in nodes]))
    if chem_embeddings:
        dim = len(next(iter(chem_embeddings.values())))
        blocks.append(np.stack([chem_embeddings.get(g.nodes[n].get("name"), np.zeros(dim, np.float32))
                                for n in nodes]).astype(np.float32))
    x = torch.tensor(np.hstack(blocks), dtype=torch.float32)
    pairs = {(idx[u], idx[v]) for u, v in g.edges() if u != v}
    pairs |= {(b, a) for a, b in pairs}
    edge_index = torch.tensor(sorted(pairs), dtype=torch.long).t().contiguous() if pairs else torch.zeros((2, 0), dtype=torch.long)
    return GraphTensors(Data(x=x, edge_index=edge_index), idx, nodes, types)
