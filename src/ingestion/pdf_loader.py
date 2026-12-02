"""PDF loading, text extraction and table extraction.

Text: PyMuPDF (default) or pdfplumber.
Tables: pdfplumber, camelot and tabula-py, tried in the configured order; results are pooled.
Every backend is imported lazily so the package works without the ones you don't install.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..schema import Paper
from ..utils import get_logger, has_module, optional_import, write_json

log = get_logger(__name__)


@dataclass
class PDFDocument:
    path: Path
    backend: str
    handle: object  # fitz.Document or pdfplumber.PDF

    def close(self) -> None:
        try:
            self.handle.close()
        except Exception:
            pass


def paper_id_for(path: str | Path) -> str:
    """Stable short id from the file contents."""
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def load_pdf(path: str | Path, backend: str = "pymupdf") -> PDFDocument:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if backend == "pymupdf" and (has_module("pymupdf") or has_module("fitz")):
        pymupdf = optional_import("pymupdf") if has_module("pymupdf") else optional_import("fitz")
        return PDFDocument(path, "pymupdf", pymupdf.open(str(path)))
    pdfplumber = optional_import("pdfplumber", "pdf")
    return PDFDocument(path, "pdfplumber", pdfplumber.open(str(path)))


def extract_text(pdf: PDFDocument) -> str:
    if pdf.backend == "pymupdf":
        pages = [page.get_text("text") for page in pdf.handle]
    else:
        pages = [page.extract_text() or "" for page in pdf.handle.pages]
    text = "\n".join(pages)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # de-hyphenate line breaks
    return re.sub(r"[ \t]+", " ", text).strip()


def _clean_table(rows: list[list]) -> pd.DataFrame | None:
    rows = [[("" if c is None else str(c).strip()) for c in r] for r in rows if r and any(c for c in r)]
    if len(rows) < 2:
        return None
    header, body = rows[0], rows[1:]
    header = [h or f"col_{i}" for i, h in enumerate(header)]
    width = len(header)
    body = [(r + [""] * width)[:width] for r in body]
    return pd.DataFrame(body, columns=header)


def extract_tables(pdf: PDFDocument, backends: list[str] | None = None) -> list[pd.DataFrame]:
    """Extract tables with every available backend in ``backends`` order. Each table gets
    ``attrs['page']`` and ``attrs['backend']``."""
    backends = backends or ["pdfplumber", "camelot", "tabula"]
    tables: list[pd.DataFrame] = []
    for b in backends:
        try:
            if b == "pdfplumber" and has_module("pdfplumber"):
                import pdfplumber
                with pdfplumber.open(str(pdf.path)) as doc:
                    for pno, page in enumerate(doc.pages, 1):
                        for raw in page.extract_tables():
                            df = _clean_table(raw)
                            if df is not None:
                                df.attrs.update(page=pno, backend=b)
                                tables.append(df)
            elif b == "camelot" and has_module("camelot"):
                import camelot
                for t in camelot.read_pdf(str(pdf.path), pages="all", flavor="lattice"):
                    df = _clean_table(t.df.values.tolist())
                    if df is not None:
                        df.attrs.update(page=int(t.page), backend=b)
                        tables.append(df)
            elif b == "tabula" and has_module("tabula"):
                import tabula
                for df in tabula.read_pdf(str(pdf.path), pages="all", multiple_tables=True):
                    if len(df) > 0:
                        df.attrs.update(page=None, backend=b)
                        tables.append(df)
        except Exception as exc:
            log.warning("Table backend %s failed on %s: %s", b, pdf.path.name, exc)
        if tables:
            break  # first backend that finds tables wins; avoids duplicate tables
    return tables


_ABSTRACT_RE = re.compile(r"\babstract\b[:.\s]*(.+?)(?=\n\s*(?:\d\.?\s*)?(?:keywords|introduction|1\.\s|background)\b)",
                          re.IGNORECASE | re.DOTALL)


def parse_sections(text: str, metadata_title: str | None = None) -> dict[str, str]:
    """Heuristic title/abstract split. Title: PDF metadata, else the first substantial line."""
    title = (metadata_title or "").strip()
    if not title:
        for line in text.splitlines():
            line = line.strip()
            if 20 <= len(line) <= 300 and not line.lower().startswith(("journal", "doi", "http", "received")):
                title = line
                break
    m = _ABSTRACT_RE.search(text[:20000])
    abstract = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
    return {"title": title, "abstract": abstract}


def ingest_pdf(path: str | Path, text_dir: str | Path | None = None, table_dir: str | Path | None = None,
               text_backend: str = "pymupdf", table_backends: list[str] | None = None) -> tuple[Paper, list[pd.DataFrame]]:
    """Full Stage 1 for one PDF. Writes ``<paper_id>.json`` (paper record) and ``<paper_id>_tN.csv``."""
    path = Path(path)
    pdf = load_pdf(path, text_backend)
    try:
        text = extract_text(pdf)
        meta_title = None
        if pdf.backend == "pymupdf":
            meta_title = (pdf.handle.metadata or {}).get("title")
        sections = parse_sections(text, meta_title)
        tables = extract_tables(pdf, table_backends)
    finally:
        pdf.close()
    paper = Paper(paper_id=paper_id_for(path), title=sections["title"], abstract=sections["abstract"],
                  full_text=text, source_path=str(path))
    if text_dir:
        write_json(paper.to_dict(), Path(text_dir) / f"{paper.paper_id}.json")
    if table_dir:
        save_tables(tables, paper.paper_id, table_dir)
    return paper, tables


def save_tables(tables: list[pd.DataFrame], paper_id: str, table_dir: str | Path) -> None:
    """Write ``<paper_id>_tN.csv`` per table, plus ``<paper_id>_tN.caption.txt`` when a caption exists."""
    table_dir = Path(table_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(tables):
        t.to_csv(table_dir / f"{paper_id}_t{i}.csv", index=False)
        caption = " ".join(filter(None, [t.attrs.get("label"), t.attrs.get("caption")]))
        if caption:
            (table_dir / f"{paper_id}_t{i}.caption.txt").write_text(caption, encoding="utf-8")


def ingest_file(path: str | Path, text_dir: str | Path | None = None, table_dir: str | Path | None = None,
                text_backend: str = "pymupdf", table_backends: list[str] | None = None) -> tuple[Paper, list[pd.DataFrame]]:
    """Ingest a PDF or a JATS XML full text (``.xml``, as saved by ``nanoformkg collect``)."""
    path = Path(path)
    if path.suffix.lower() == ".xml":
        from .jats import parse_jats
        paper, tables = parse_jats(path)
        if text_dir:
            write_json(paper.to_dict(), Path(text_dir) / f"{paper.paper_id}.json")
        if table_dir:
            save_tables(tables, paper.paper_id, table_dir)
        return paper, tables
    return ingest_pdf(path, text_dir, table_dir, text_backend, table_backends)
