"""Export the NetworkX KG to Neo4j (optional) or to a Cypher script.

Nodes get the label of their ``type`` and a unique ``id``; relationships keep their attributes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import networkx as nx

from ..utils import optional_import


def _props(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (str, int, float, bool)) and k != "type"}


def to_cypher(g: nx.MultiDiGraph) -> list[str]:
    stmts = [f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{t}) REQUIRE n.id IS UNIQUE;"
             for t in sorted({d["type"] for _, d in g.nodes(data=True)})]
    for n, d in g.nodes(data=True):
        props = {"id": n, **_props(d)}
        stmts.append(f"MERGE (n:{d['type']} {{id: {json.dumps(n)}}}) SET n += {_cypher_map(props)};")
    for u, v, d in g.edges(data=True):
        props = _props({k: val for k, val in d.items() if k != "relation"})
        stmts.append(
            f"MATCH (a {{id: {json.dumps(u)}}}), (b {{id: {json.dumps(v)}}}) "
            f"MERGE (a)-[r:{d['relation']}]->(b)" + (f" SET r += {_cypher_map(props)};" if props else ";"))
    return stmts


def _cypher_map(d: dict) -> str:
    return "{" + ", ".join(f"`{k}`: {json.dumps(v)}" for k, v in d.items()) + "}"


def write_cypher(g: nx.MultiDiGraph, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(to_cypher(g)) + "\n")
    return path


def export_to_neo4j(g: nx.MultiDiGraph, uri: str = "bolt://localhost:7687", user: str = "neo4j",
                    password: str | None = None, batch_size: int = 500, clear: bool = False) -> None:
    neo4j = optional_import("neo4j", "graph")
    password = password or os.environ.get("NEO4J_PASSWORD")
    driver = neo4j.GraphDatabase.driver(uri, auth=(user, password))
    with driver.session() as s:
        if clear:
            s.run("MATCH (n) DETACH DELETE n")
        by_type: dict[str, list[dict]] = {}
        for n, d in g.nodes(data=True):
            by_type.setdefault(d["type"], []).append({"id": n, **_props(d)})
        for t, rows in by_type.items():
            s.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{t}) REQUIRE n.id IS UNIQUE")
            for i in range(0, len(rows), batch_size):
                s.run(f"UNWIND $rows AS row MERGE (n:{t} {{id: row.id}}) SET n += row", rows=rows[i:i + batch_size])
        by_rel: dict[str, list[dict]] = {}
        for u, v, d in g.edges(data=True):
            by_rel.setdefault(d["relation"], []).append(
                {"a": u, "b": v, "props": _props({k: x for k, x in d.items() if k != "relation"})})
        for rel, rows in by_rel.items():
            for i in range(0, len(rows), batch_size):
                s.run(f"UNWIND $rows AS row MATCH (a {{id: row.a}}), (b {{id: row.b}}) "
                      f"MERGE (a)-[r:{rel}]->(b) SET r += row.props", rows=rows[i:i + batch_size])
    driver.close()
