"""Common KG queries implemented on NetworkX (with the equivalent Cypher for Neo4j users)."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from .builder import node_id

CYPHER = {
    "formulations_for_drug": "MATCH (d:Drug {name: $drug})-[:LOADED_IN]->(f:Formulation) RETURN f",
    "polymers_for_drug": ("MATCH (d:Drug {name: $drug})-[:LOADED_IN]->(f)-[:USES_POLYMER]->(p:Polymer) "
                          "RETURN p.name AS polymer, count(f) AS n, avg(f.ee_pct) AS mean_ee ORDER BY n DESC"),
}


def formulations_for(g: nx.MultiDiGraph, node_type: str, name: str) -> list[str]:
    """Formulation node ids connected to the given component (any relation direction)."""
    nid = node_id(node_type, name)
    if nid not in g:
        return []
    neigh = set(g.predecessors(nid)) | set(g.successors(nid))
    return sorted(n for n in neigh if g.nodes[n].get("type") == "Formulation")


def formulation_table(g: nx.MultiDiGraph, formulation_ids: list[str] | None = None) -> pd.DataFrame:
    """Flatten formulation nodes (with their components) into a DataFrame."""
    rows = []
    ids = formulation_ids or [n for n, d in g.nodes(data=True) if d.get("type") == "Formulation"]
    for f in ids:
        d = g.nodes[f]
        row = {"formulation_id": d.get("name"), **{k: v for k, v in d.items() if k not in ("type", "name")}}
        for _, v, e in g.out_edges(f, data=True):
            t = g.nodes[v].get("type")
            if t in ("Drug", "Polymer", "Surfactant", "Method"):
                row[t.lower()] = g.nodes[v]["name"]
            elif t == "Paper":
                row["paper_id"] = g.nodes[v]["name"]
        rows.append(row)
    df = pd.DataFrame(rows)
    lead = [c for c in ["formulation_id", "paper_id", "drug", "polymer", "surfactant", "method",
                        "size_nm", "pdi", "zeta_mv", "ee_pct"] if c in df]
    return df[lead + [c for c in df.columns if c not in lead]]


def component_summary(g: nx.MultiDiGraph, drug: str) -> pd.DataFrame:
    """Polymers used with a drug, with formulation counts and mean outcomes."""
    df = formulation_table(g, formulations_for(g, "Drug", drug))
    if df.empty or "polymer" not in df:
        return pd.DataFrame()
    agg = {c: "mean" for c in ("size_nm", "pdi", "zeta_mv", "ee_pct") if c in df}
    out = df.groupby("polymer").agg(n=("formulation_id", "count"), **{f"mean_{c}": (c, a) for c, a in agg.items()})
    return out.sort_values("n", ascending=False).reset_index()
