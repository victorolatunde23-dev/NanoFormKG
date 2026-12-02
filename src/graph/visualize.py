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


# neon palette for the dark dashboard
DARK_COLORS = {"Drug": "#ff3d7f", "Polymer": "#00e5ff", "Surfactant": "#ffb000", "Method": "#39ff88",
               "Formulation": "#7c8cff", "Property": "#c77dff", "Paper": "#6b7785"}


def to_pyvis_html(g: nx.MultiDiGraph, path: str | Path | None = None, height: str = "700px",
                  dark: bool = False, center: str | None = None) -> str:
    pyvis = optional_import("pyvis.network", "app")
    kw = {"bgcolor": "#070b10", "font_color": "#c9d1d9"} if dark else {}
    net = pyvis.Network(height=height, width="100%", directed=True, notebook=False, cdn_resources="in_line", **kw)
    palette = DARK_COLORS if dark else COLORS
    for n, d in g.nodes(data=True):
        # names come from parsed papers: escape them before they reach the HTML page
        name = _html.escape(str(d.get("name", n)))
        extra = {"size": 28, "borderWidth": 3} if n == center else {}
        if dark:
            extra["font"] = {"face": "monospace", "color": "#c9d1d9", "size": 12}
        net.add_node(n, label=name, title=f"{_html.escape(str(d.get('type')))}: {name}",
                     color=palette.get(d.get("type"), "#cccccc"), **extra)
    for u, v, d in g.edges(data=True):
        rel = _html.escape(str(d.get("relation")))
        ekw = {"color": "#2b3a4a", "font": {"face": "monospace", "color": "#5c6b7a", "size": 9,
                                            "strokeWidth": 0}} if dark else {}
        net.add_edge(u, v, title=rel, label=rel, **ekw)
    net.toggle_physics(True)
    html = net.generate_html()
    if path:
        Path(path).write_text(html, encoding="utf-8")
    return html
