"""Build the nanoparticle formulation knowledge graph in NetworkX.

Node types: Drug, Polymer, Surfactant, Method, Formulation, Property, Paper
Relations:  CONTAINS_DRUG, USES_POLYMER, USES_SURFACTANT, PREPARED_BY, ACHIEVES_SIZE,
            ACHIEVES_PDI, ACHIEVES_ZETA, ACHIEVES_EE, REPORTED_IN, plus LOADED_IN (Drug -> Formulation)
            as the inverse of CONTAINS_DRUG, matching the spec's example query.

Property values become binned Property nodes (e.g. ``Property:Size:100-200nm``) so that formulations
with similar outcomes share neighbours (useful for KGE / GNN link prediction); the exact value is kept
on the edge as ``value``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import networkx as nx
import pandas as pd

NODE_TYPES = ["Drug", "Polymer", "Surfactant", "Method", "Formulation", "Property", "Paper"]
RELATION_TYPES = ["CONTAINS_DRUG", "USES_POLYMER", "USES_SURFACTANT", "PREPARED_BY", "ACHIEVES_SIZE",
                  "ACHIEVES_PDI", "ACHIEVES_ZETA", "ACHIEVES_EE", "REPORTED_IN", "LOADED_IN"]

COMPONENT_RELATIONS = {
    "drug": ("Drug", "CONTAINS_DRUG"),
    "polymer": ("Polymer", "USES_POLYMER"),
    "surfactant": ("Surfactant", "USES_SURFACTANT"),
    "method": ("Method", "PREPARED_BY"),
}

# property column -> (relation, label, bin edges, unit)
PROPERTY_BINS = {
    "size_nm": ("ACHIEVES_SIZE", "Size", [0, 50, 100, 150, 200, 300, 500, 1000, math.inf], "nm"),
    "pdi": ("ACHIEVES_PDI", "PDI", [0, 0.1, 0.2, 0.3, 0.5, 1.0001], ""),
    "zeta_mv": ("ACHIEVES_ZETA", "Zeta", [-100, -30, -10, 10, 30, 100], "mV"),
    "ee_pct": ("ACHIEVES_EE", "EE", [0, 25, 50, 70, 85, 100.0001], "%"),
}


def node_id(node_type: str, name: str) -> str:
    return f"{node_type}:{name}"


def _fmt(x: float) -> str:
    return "inf" if math.isinf(x) else f"{x:g}"


def property_bin(column: str, value: float) -> str | None:
    _, label, edges, unit = PROPERTY_BINS[column]
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo <= value < hi:
            hi_s = _fmt(round(hi, 2)) if not math.isinf(hi) else "inf"
            return f"{label}:{_fmt(lo)}-{hi_s}{unit}"
    return None


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


class KnowledgeGraphBuilder:
    def __init__(self, add_loaded_in: bool = True):
        self.g = nx.MultiDiGraph()
        self.add_loaded_in = add_loaded_in

    def _node(self, ntype: str, name: str, **attrs) -> str:
        nid = node_id(ntype, name)
        if nid not in self.g:
            self.g.add_node(nid, type=ntype, name=name, **attrs)
        else:
            self.g.nodes[nid].update({k: v for k, v in attrs.items() if v is not None})
        return nid

    def _edge(self, u: str, v: str, rel: str, **attrs) -> None:
        if not any(d.get("relation") == rel for d in self.g.get_edge_data(u, v, default={}).values()):
            self.g.add_edge(u, v, key=rel, relation=rel, **attrs)

    def add_paper(self, paper_id: str, title: str = "", doi: str | None = None, year: int | None = None) -> str:
        return self._node("Paper", str(paper_id), title=title, doi=doi, year=year)

    def add_formulation(self, rec: dict) -> str:
        fid = self._node("Formulation", str(rec["formulation_id"]),
                         **{k: rec.get(k) for k in ("drug_conc_mg", "polymer_conc_mg", "surfactant_conc_pct",
                                                    "sonication_time_min", "ph", "temperature_c",
                                                    "mixing_rate_rpm", "size_nm", "pdi", "zeta_mv", "ee_pct",
                                                    "source") if not _missing(rec.get(k))})
        for col, (ntype, rel) in COMPONENT_RELATIONS.items():
            if not _missing(rec.get(col)):
                comp = self._node(ntype, str(rec[col]))
                self._edge(fid, comp, rel)
                if col == "drug" and self.add_loaded_in:
                    self._edge(comp, fid, "LOADED_IN")
        for col, (rel, _, _, _) in PROPERTY_BINS.items():
            v = rec.get(col)
            if _missing(v):
                continue
            b = property_bin(col, float(v))
            if b:
                pid = self._node("Property", b, property=col)
                self._edge(fid, pid, rel, value=float(v))
        if not _missing(rec.get("paper_id")):
            paper = self._node("Paper", str(rec["paper_id"]))
            self._edge(fid, paper, "REPORTED_IN")
        return fid

    def add_formulations(self, records: Iterable[dict] | pd.DataFrame) -> "KnowledgeGraphBuilder":
        if isinstance(records, pd.DataFrame):
            records = records.to_dict("records")
        for rec in records:
            self.add_formulation(rec)
        return self

    def build(self) -> nx.MultiDiGraph:
        return self.g

    def stats(self) -> dict:
        types: dict[str, int] = {}
        for _, d in self.g.nodes(data=True):
            types[d["type"]] = types.get(d["type"], 0) + 1
        rels: dict[str, int] = {}
        for _, _, d in self.g.edges(data=True):
            rels[d["relation"]] = rels.get(d["relation"], 0) + 1
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(),
                "node_types": types, "relations": rels}


def triples(g: nx.MultiDiGraph, exclude: set[str] | None = None) -> list[tuple[str, str, str]]:
    """(head, relation, tail) triples, e.g. for PyKEEN. LOADED_IN is excluded by default (redundant inverse)."""
    exclude = {"LOADED_IN"} if exclude is None else exclude
    return [(u, d["relation"], v) for u, v, d in g.edges(data=True) if d["relation"] not in exclude]


def save_graph(g: nx.MultiDiGraph, path: str | Path) -> Path:
    """Save as node-link JSON (lossless, includes attributes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(g, edges="edges")
    path.write_text(json.dumps(data, default=str))
    return path


def load_graph(path: str | Path) -> nx.MultiDiGraph:
    data = json.loads(Path(path).read_text())
    return nx.node_link_graph(data, directed=True, multigraph=True, edges="edges")


TARGET_RELATIONS = {"ACHIEVES_SIZE", "ACHIEVES_PDI", "ACHIEVES_ZETA", "ACHIEVES_EE"}


def without_relations(g: nx.MultiDiGraph, relations: set[str] = TARGET_RELATIONS) -> nx.MultiDiGraph:
    """Copy of ``g`` without the given relations (and any nodes left isolated, e.g. Property nodes).

    Use this view to train KG embeddings that feed property prediction: embeddings learned on the
    full graph have seen the outcome edges of test-fold formulations (target leakage).
    """
    h = nx.MultiDiGraph()
    h.add_nodes_from(g.nodes(data=True))
    h.add_edges_from((u, v, k, d) for u, v, k, d in g.edges(keys=True, data=True) if d["relation"] not in relations)
    h.remove_nodes_from([n for n in list(h.nodes) if h.degree(n) == 0])
    return h
