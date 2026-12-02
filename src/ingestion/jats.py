"""Parse JATS XML full texts (Europe PMC / PubMed Central) into a Paper record and tables.

Tables come straight from ``<table-wrap>`` elements, so no PDF table detection is involved.
Each table's caption is kept in ``df.attrs['caption']``; it often names the drug and polymer.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from ..schema import Paper


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(el) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""


def _find(root, name: str):
    for el in root.iter():
        if _local(el.tag) == name:
            return el
    return None


def _findall(root, name: str):
    return [el for el in root.iter() if _local(el.tag) == name]


def _rows(section) -> list[list[str]]:
    """Rows of a thead/tbody as a grid, expanding colspan and rowspan so columns stay aligned.
    A rowspan cell's text is placed in its first row only (later rows get "")."""
    rows: list[list[str]] = []
    pending: dict[int, int] = {}  # column -> rows still covered by a rowspan from above
    for tr in [el for el in section.iter() if _local(el.tag) == "tr"]:
        row: list[str] = []
        col = 0

        def skip_spanned():
            nonlocal col
            while pending.get(col, 0) > 0:
                pending[col] -= 1
                row.append("")
                col += 1

        for cell in tr:
            if _local(cell.tag) not in ("td", "th"):
                continue
            skip_spanned()
            cspan = int(cell.get("colspan", "1") or 1)
            rspan = int(cell.get("rowspan", "1") or 1)
            for k in range(cspan):
                row.append(_text(cell) if k == 0 else "")
                if rspan > 1:
                    pending[col] = rspan - 1
                col += 1
        skip_spanned()
        rows.append(row)
    return rows


def parse_table(wrap) -> pd.DataFrame | None:
    table = _find(wrap, "table")
    if table is None:
        return None
    head = _find(table, "thead")
    body = _find(table, "tbody")
    head_rows = _rows(head) if head is not None else []
    body_rows = _rows(body) if body is not None else _rows(table)
    if head is None and body_rows:
        head_rows, body_rows = body_rows[:1], body_rows[1:]
    if not head_rows or not body_rows:
        return None
    width = max(len(r) for r in head_rows + body_rows)
    head_rows = [(r + [""] * width)[:width] for r in head_rows]
    # multi-row headers: join each column's parts ("Size" + "(nm)" -> "Size (nm)")
    header = [" ".join(p for p in (r[i] for r in head_rows) if p).strip() or f"col_{i}" for i in range(width)]
    seen: dict[str, int] = {}
    for i, h in enumerate(header):  # make duplicate names unique
        if h in seen:
            seen[h] += 1
            header[i] = f"{h}_{seen[h]}"
        else:
            seen[h] = 0
    body_rows = [(r + [""] * width)[:width] for r in body_rows if any(c for c in r)]
    df = pd.DataFrame(body_rows, columns=header)
    df.attrs["caption"] = _text(_find(wrap, "caption"))
    df.attrs["label"] = _text(_find(wrap, "label"))
    df.attrs["backend"] = "jats"
    return df


def parse_jats(path: str | Path, paper_id: str | None = None) -> tuple[Paper, list[pd.DataFrame]]:
    path = Path(path)
    root = ET.parse(path).getroot()
    meta = _find(root, "article-meta")
    title = _text(_find(meta if meta is not None else root, "article-title"))
    abstract = _text(_find(meta if meta is not None else root, "abstract"))
    doi = None
    for aid in _findall(meta if meta is not None else root, "article-id"):
        if aid.get("pub-id-type") == "doi":
            doi = _text(aid)
    year = None
    pub = _find(meta if meta is not None else root, "pub-date")
    if pub is not None:
        y = _text(_find(pub, "year"))
        year = int(y) if y.isdigit() else None
    body = _find(root, "body")
    paragraphs = []
    if body is not None:
        for el in body.iter():
            name = _local(el.tag)
            if name == "title" or name == "p":
                t = _text(el)
                if t:
                    paragraphs.append(t)
    tables = [t for t in (parse_table(w) for w in _findall(root, "table-wrap")) if t is not None]
    pid = paper_id or path.stem  # collector names files <PMCID>.xml, matching metadata.json
    paper = Paper(paper_id=pid, title=title, abstract=abstract, full_text="\n".join(paragraphs), doi=doi,
                  year=year, source_path=str(path))
    return paper, tables
