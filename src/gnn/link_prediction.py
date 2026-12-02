"""GNN link prediction on the formulation KG.

Two heads on top of a shared encoder (GraphSAGE | GAT | GCN):

1. **Link head**: predicts missing Formulation-component edges (e.g. which polymer a formulation
   uses). Evaluated with held-out edges + negative sampling (AUC / AP).
2. **EE head**: given a Drug node and a Polymer node, regresses the expected encapsulation
   efficiency, trained on the mean EE of known drug-polymer pairs. This answers the spec's
   "Drug A ? Polymer B -> likely EE" question.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from ..evaluation.metrics import ranking_metrics, regression_metrics
from ..utils import optional_import
from ..graph.builder import without_relations
from .data import GraphTensors, to_pyg

torch = optional_import("torch", "gnn")
nn = torch.nn
F = torch.nn.functional
pyg_nn = optional_import("torch_geometric.nn", "gnn")
pyg_utils = optional_import("torch_geometric.utils", "gnn")


class Encoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64, arch: str = "graphsage", layers: int = 2, heads: int = 2):
        super().__init__()
        self.convs = nn.ModuleList()
        dims = [in_dim] + [hidden] * layers
        for i in range(layers):
            if arch == "graphsage":
                conv = pyg_nn.SAGEConv(dims[i], dims[i + 1])
            elif arch == "gcn":
                conv = pyg_nn.GCNConv(dims[i], dims[i + 1])
            elif arch == "gat":
                conv = pyg_nn.GATConv(dims[i], dims[i + 1] // heads, heads=heads)
            else:
                raise ValueError(f"Unknown GNN architecture '{arch}'")
            self.convs.append(conv)

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.dropout(F.relu(x), p=0.2, training=self.training)
        return x


class LinkModel(nn.Module):
    """Encoder + heads. ``num_nodes`` > 0 adds a learnable per-node embedding (transductive), which
    lets nodes with identical input features (e.g. all Drug nodes when only type one-hots are given)
    become distinguishable."""

    def __init__(self, in_dim: int, hidden: int, arch: str, num_nodes: int = 0):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, hidden) if num_nodes else None
        self.encoder_ = Encoder(in_dim + (hidden if num_nodes else 0), hidden, arch)
        self.ee_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def encoder(self, x, edge_index):
        if self.node_emb is not None:
            x = torch.cat([x, self.node_emb.weight], dim=-1)
        return self.encoder_(x, edge_index)

    @staticmethod
    def link_logits(z, pairs):
        return (z[pairs[0]] * z[pairs[1]]).sum(-1)

    def ee(self, z, pairs):
        return self.ee_head(torch.cat([z[pairs[0]], z[pairs[1]]], -1)).squeeze(-1)


def drug_polymer_ee(g: nx.MultiDiGraph) -> dict[tuple[str, str], float]:
    """Mean EE for each observed (Drug node, Polymer node) pair."""
    acc: dict[tuple[str, str], list[float]] = {}
    for f, d in g.nodes(data=True):
        if d.get("type") != "Formulation" or d.get("ee_pct") is None:
            continue
        drugs = [v for _, v, e in g.out_edges(f, data=True) if e["relation"] == "CONTAINS_DRUG"]
        polys = [v for _, v, e in g.out_edges(f, data=True) if e["relation"] == "USES_POLYMER"]
        for a in drugs:
            for b in polys:
                acc.setdefault((a, b), []).append(float(d["ee_pct"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


@dataclass
class GNNLinkPredictor:
    arch: str = "graphsage"
    hidden: int = 64
    epochs: int = 200
    lr: float = 0.01
    test_frac: float = 0.15
    seed: int = 42
    target_relations: tuple[str, ...] = ("USES_POLYMER", "USES_SURFACTANT", "CONTAINS_DRUG", "PREPARED_BY")
    exclude_relations: tuple[str, ...] = ("ACHIEVES_EE",)   # hidden from message passing (EE is a target)
    learn_node_embeddings: bool = True
    metrics: dict = field(default_factory=dict)

    def fit(self, g: nx.MultiDiGraph, features=None, chem_embeddings=None) -> "GNNLinkPredictor":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        if self.exclude_relations:
            g = without_relations(g, set(self.exclude_relations))
        self.g = g
        gt: GraphTensors = to_pyg(g, features, chem_embeddings)
        self.gt = gt
        idx = gt.node_index

        # Held-out target edges (Formulation -> component); removed from the message-passing graph.
        target = [(idx[u], idx[v]) for u, v, d in g.edges(data=True) if d["relation"] in self.target_relations]
        rng.shuffle(target)
        n_test = max(1, int(len(target) * self.test_frac))
        test_pos, train_pos = target[:n_test], target[n_test:]
        test_set = set(test_pos) | {(b, a) for a, b in test_pos}
        ei = gt.data.edge_index.t().tolist()
        mp_edges = torch.tensor([e for e in ei if tuple(e) not in test_set], dtype=torch.long).t()
        self.mp_edge_index = mp_edges
        train_pos_t = torch.tensor(train_pos, dtype=torch.long).t()
        test_pos_t = torch.tensor(test_pos, dtype=torch.long).t()

        # Type-aware negatives for evaluation: formulation paired with a random component of the same type.
        type_nodes: dict[str, list[int]] = {}
        for i, t in enumerate(gt.node_types):
            type_nodes.setdefault(t, []).append(i)
        existing = set(map(tuple, gt.data.edge_index.t().tolist()))

        def negatives(pos):
            neg = []
            for a, b in pos:
                pool = type_nodes[gt.node_types[b]]
                for _ in range(10):
                    c = int(rng.choice(pool))
                    if (a, c) not in existing:
                        neg.append((a, c))
                        break
            return torch.tensor(neg, dtype=torch.long).t() if neg else torch.zeros((2, 0), dtype=torch.long)

        test_neg = negatives(test_pos)
        train_pos_list = train_pos

        ee_pairs = drug_polymer_ee(g)
        pairs = [(idx[a], idx[b]) for a, b in ee_pairs]
        ee_y = np.array(list(ee_pairs.values()), dtype=np.float32)
        perm = rng.permutation(len(pairs))
        n_ee_test = max(1, int(len(pairs) * 0.2)) if len(pairs) >= 5 else 0
        ee_test_i, ee_train_i = perm[:n_ee_test], perm[n_ee_test:]
        self.ee_mean, self.ee_std = float(ee_y.mean()) if len(ee_y) else 0.0, float(ee_y.std() or 1.0) if len(ee_y) else 1.0
        ee_pairs_t = torch.tensor(pairs, dtype=torch.long).t() if pairs else None
        ee_y_t = torch.tensor((ee_y - self.ee_mean) / self.ee_std) if pairs else None

        self.model = LinkModel(gt.data.x.shape[1], self.hidden, self.arch,
                               gt.data.x.shape[0] if self.learn_node_embeddings else 0)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=5e-4)
        x = gt.data.x
        for _ in range(self.epochs):
            self.model.train()
            opt.zero_grad()
            z = self.model.encoder(x, mp_edges)
            # half random negatives, half type-aware "hard" negatives (same component type)
            rand_neg = pyg_utils.negative_sampling(mp_edges, num_nodes=x.shape[0],
                                                   num_neg_samples=train_pos_t.shape[1] // 2 + 1)
            hard_neg = negatives(train_pos_list)
            neg = torch.cat([rand_neg, hard_neg], dim=1)
            logits = torch.cat([self.model.link_logits(z, train_pos_t), self.model.link_logits(z, neg)])
            labels = torch.cat([torch.ones(train_pos_t.shape[1]), torch.zeros(neg.shape[1])])
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            if ee_pairs_t is not None and len(ee_train_i):
                tr = torch.tensor(ee_train_i, dtype=torch.long)
                loss = loss + F.mse_loss(self.model.ee(z, ee_pairs_t[:, tr]), ee_y_t[tr])
            loss.backward()
            opt.step()

        self.model.eval()
        with torch.no_grad():
            z = self.model.encoder(x, mp_edges)
            self.z = z
            s = torch.cat([self.model.link_logits(z, test_pos_t), self.model.link_logits(z, test_neg)]).sigmoid().numpy()
            y = np.r_[np.ones(test_pos_t.shape[1]), np.zeros(test_neg.shape[1])]
            self.metrics = {"arch": self.arch, **ranking_metrics(y, s)}
            if ee_pairs_t is not None and n_ee_test:
                te = torch.tensor(ee_test_i, dtype=torch.long)
                pred = self.model.ee(z, ee_pairs_t[:, te]).numpy() * self.ee_std + self.ee_mean
                self.metrics.update({f"ee_{k}": v for k, v in regression_metrics(ee_y[ee_test_i], pred).items()})
        return self

    def score_link(self, u: str, v: str) -> float:
        """Probability that an edge exists between two nodes (e.g. a formulation and a polymer)."""
        i, j = self.gt.node_index[u], self.gt.node_index[v]
        return float(torch.sigmoid((self.z[i] * self.z[j]).sum()).item())

    def predict_ee(self, drug: str, polymer: str) -> float:
        """Predicted EE (%) for a Drug-Polymer pair, e.g. predict_ee('Curcumin', 'PCL')."""
        i, j = self.gt.node_index[f"Drug:{drug}"], self.gt.node_index[f"Polymer:{polymer}"]
        with torch.no_grad():
            v = self.model.ee(self.z, torch.tensor([[i], [j]])).item() * self.ee_std + self.ee_mean
        return float(np.clip(v, 0, 100))

    def rank_polymers(self, drug: str, top_k: int = 5) -> list[tuple[str, float]]:
        polys = [n for n, t in zip(self.gt.index_node, self.gt.node_types) if t == "Polymer"]
        scored = [(p.split(":", 1)[1], self.predict_ee(drug, p.split(":", 1)[1])) for p in polys]
        return sorted(scored, key=lambda x: -x[1])[:top_k]


def compare_architectures(g, archs=("graphsage", "gat", "gcn"), **kw) -> list[dict]:
    return [GNNLinkPredictor(arch=a, **kw).fit(g).metrics for a in archs]
