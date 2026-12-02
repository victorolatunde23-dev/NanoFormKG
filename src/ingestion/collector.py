"""Literature collection from Europe PMC (open-access subset).

Searches the Europe PMC REST API and downloads open-access full texts into ``data/raw_pdfs``.
The default format is JATS XML from the REST ``fullTextXML`` endpoint: Europe PMC serves it to
scripts (its PDF links on europepmc.org return 403 to non-browser clients), and its tables are
already structured, so no PDF table extraction is needed. Only open-access texts are fetched.
"""

from __future__ import annotations

import time
from pathlib import Path

import requests

from ..utils import get_logger, write_json

log = get_logger(__name__)

SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
FULLTEXT_XML_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
HEADERS = {"User-Agent": "nanoformkg/0.1 (open-access literature mining; python-requests)"}


def search_europepmc(query: str, max_results: int = 50, open_access_only: bool = True,
                     session: requests.Session | None = None) -> list[dict]:
    s = session or requests.Session()
    s.headers.update(HEADERS)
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


def download_fulltext(records: list[dict], out_dir: str | Path, delay_s: float = 0.5,
                      session: requests.Session | None = None) -> list[Path]:
    """Save ``<pmcid>.xml`` (JATS) for each record that has an open-access full text in Europe PMC."""
    s = session or requests.Session()
    s.headers.update(HEADERS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved, missing = [], 0
    for rec in records:
        pmcid = rec.get("pmcid")
        if not pmcid:
            missing += 1
            continue
        dest = out_dir / f"{pmcid}.xml"
        if dest.exists():
            saved.append(dest)
            continue
        try:
            r = s.get(FULLTEXT_XML_URL.format(pmcid=pmcid), timeout=60)
            if r.ok and b"<article" in r.content[:5000]:
                dest.write_bytes(r.content)
                saved.append(dest)
            else:
                missing += 1
                log.info("No full text for %s (status %s)", pmcid, r.status_code)
        except requests.RequestException as exc:
            missing += 1
            log.warning("Download failed for %s: %s", pmcid, exc)
        time.sleep(delay_s)
    if missing and not saved:
        log.warning("No full texts downloaded. Check that www.ebi.ac.uk is reachable from this machine.")
    return saved


def collect(query: str, out_dir: str | Path, max_results: int = 50, open_access_only: bool = True) -> list[dict]:
    """Search, save metadata to ``<out_dir>/metadata.json`` and download available full texts (XML)."""
    records = search_europepmc(query, max_results, open_access_only)
    write_json(records, Path(out_dir) / "metadata.json")
    paths = download_fulltext(records, out_dir)
    log.info("Collected %d records, downloaded %d full texts", len(records), len(paths))
    return records
