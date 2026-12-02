"""Interactive KG visualisation with PyVis (optional)."""

from __future__ import annotations

import html as _html
from pathlib import Path

import networkx as nx

from ..utils import optional_import

COLORS = {"Drug": "#e4572e", "Polymer": "#29335c", "Surfactant": "#f3a712", "Method": "#a8c686",
          "Formulation": "#669bbc", "Property": "#8e7dbe", "Paper": "#999999"}


def subgraph_around(g: nx.MultiDiGraph, center: str, radius: int = 2, max_nodes: int = 300) -> nx.MultiDiGraph:
    nodes = nx.ego_graph(g.to_undirected(as_view=True), center, radius=radius).nodes
    return g.subgraph(list(nodes)[:max_nodes]).copy()


def to_pyvis_html(g: nx.MultiDiGraph, path: str | Path | None = None, height: str = "700px") -> str:
    pyvis = optional_import("pyvis.network", "app")
    net = pyvis.Network(height=height, width="100%", directed=True, notebook=False, cdn_resources="in_line")
    for n, d in g.nodes(data=True):
        # names come from parsed papers: escape them before they reach the HTML page
        name = _html.escape(str(d.get("name", n)))
        net.add_node(n, label=name, title=f"{_html.escape(str(d.get('type')))}: {name}",
                     color=COLORS.get(d.get("type"), "#cccccc"))
    for u, v, d in g.edges(data=True):
        rel = _html.escape(str(d.get("relation")))
        net.add_edge(u, v, title=rel, label=rel)
    net.toggle_physics(True)
    html = net.generate_html()
    if path:
        Path(path).write_text(html, encoding="utf-8")
    return html
