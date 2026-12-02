"""Literature collection from Europe PMC (open-access subset).

Searches the Europe PMC REST API and downloads open-access PDFs into ``data/raw_pdfs``. Only
open-access full texts are fetched; respect publisher terms for anything else.
"""

from __future__ import annotations

import time
from pathlib import Path

import requests

from ..utils import get_logger, write_json

log = get_logger(__name__)

SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PDF_URL = "https://europepmc.org/articles/{pmcid}?pdf=render"


def search_europepmc(query: str, max_results: int = 50, open_access_only: bool = True,
                     session: requests.Session | None = None) -> list[dict]:
    s = session or requests.Session()
    q = f"({query}) AND OPEN_ACCESS:y" if open_access_only else query
    results, cursor = [], "*"
    while len(results) < max_results:
        r = s.get(SEARCH_URL, params={"query": q, "format": "json", "resultType": "core",
                                      "pageSize": min(100, max_results - len(results)), "cursorMark": cursor},
                  timeout=30)
        r.raise_for_status()
        data = r.json()
        batch = data.get("resultList", {}).get("result", [])
        if not batch:
            break
        for item in batch:
            results.append({
                "paper_id": item.get("pmcid") or item.get("pmid") or item.get("id"),
                "pmcid": item.get("pmcid"),
                "pmid": item.get("pmid"),
                "doi": item.get("doi"),
                "title": item.get("title", ""),
                "abstract": item.get("abstractText", ""),
                "year": int(item["pubYear"]) if item.get("pubYear", "").isdigit() else None,
                "journal": (item.get("journalInfo") or {}).get("journal", {}).get("title"),
            })
        nxt = data.get("nextCursorMark")
        if not nxt or nxt == cursor:
            break
        cursor = nxt
    return results[:max_results]


def download_pdfs(records: list[dict], out_dir: str | Path, delay_s: float = 1.0,
                  session: requests.Session | None = None) -> list[Path]:
    s = session or requests.Session()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for rec in records:
        pmcid = rec.get("pmcid")
        if not pmcid:
            continue
        dest = out_dir / f"{pmcid}.pdf"
        if dest.exists():
            saved.append(dest)
            continue
        try:
            r = s.get(PDF_URL.format(pmcid=pmcid), timeout=60)
            if r.ok and r.content[:4] == b"%PDF":
                dest.write_bytes(r.content)
                saved.append(dest)
            else:
                log.info("No PDF for %s (status %s)", pmcid, r.status_code)
        except requests.RequestException as exc:
            log.warning("Download failed for %s: %s", pmcid, exc)
        time.sleep(delay_s)
    return saved


def collect(query: str, out_dir: str | Path, max_results: int = 50, open_access_only: bool = True) -> list[dict]:
    """Search, save metadata to ``<out_dir>/metadata.json`` and download available PDFs."""
    records = search_europepmc(query, max_results, open_access_only)
    write_json(records, Path(out_dir) / "metadata.json")
    paths = download_pdfs(records, out_dir)
    log.info("Collected %d records, downloaded %d PDFs", len(records), len(paths))
    return records
