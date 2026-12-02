"""Score extracted formulations against a hand-annotated gold set (item: measure extraction).

Workflow:
  1. ``nanoformkg annotate --n 30`` writes data/gold/gold_template.csv: the extracted rows of 30
     randomly chosen papers plus a link to each paper.
  2. Open each paper, correct the rows in place (fix values, fill blanks, delete rows that are not
     real formulations, add rows that were missed). Save as data/gold/gold.csv.
  3. ``nanoformkg eval-extraction`` scores the current formulations.csv against gold.csv, per field.

Rows are matched within each paper by greedily pairing the gold and predicted rows that agree on the
most fields. Numbers agree within ``rel_tol`` (default 5%); text fields agree case-insensitively.
"""

from __future__ import annotations

import math

import pandas as pd

DEFAULT_FIELDS = ["drug", "polymer", "surfactant", "method", "organic_solvent", "polymer_mw_kda", "la_pct",
                  "drug_conc_mg", "polymer_conc_mg", "drug_polymer_ratio", "size_nm", "pdi", "zeta_mv", "ee_pct"]


def _has(v) -> bool:
    return not (v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip()))


def _agree(g, p, rel_tol: float) -> bool:
    try:
        gf, pf = float(g), float(p)
        return abs(gf - pf) <= rel_tol * max(abs(gf), 1e-9)
    except (TypeError, ValueError):
        return str(g).strip().lower() == str(p).strip().lower()


def _score(g: dict, p: dict, fields, rel_tol) -> int:
    return sum(_has(g.get(f)) and _has(p.get(f)) and _agree(g[f], p[f], rel_tol) for f in fields)


def evaluate_extraction(gold: pd.DataFrame, pred: pd.DataFrame, fields: list[str] | None = None,
                        rel_tol: float = 0.05) -> tuple[pd.DataFrame, dict]:
    """Return ``(per_field, summary)``. Only papers present in ``gold`` are scored."""
    fields = [f for f in (fields or DEFAULT_FIELDS) if f in gold.columns]
    counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in fields}
    rows_matched = rows_missed = rows_spurious = 0
    for pid, g_df in gold.groupby("paper_id"):
        g_rows = g_df.to_dict("records")
        p_rows = pred[pred["paper_id"] == pid].to_dict("records")
        pairs = sorted(((_score(g, p, fields, rel_tol), i, j) for i, g in enumerate(g_rows)
                        for j, p in enumerate(p_rows)), reverse=True)
        used_g, used_p, matches = set(), set(), []
        for score, i, j in pairs:
            if score == 0 or i in used_g or j in used_p:
                continue
            used_g.add(i), used_p.add(j)
            matches.append((g_rows[i], p_rows[j]))
        rows_matched += len(matches)
        rows_missed += len(g_rows) - len(used_g)
        rows_spurious += len(p_rows) - len(used_p)
        for g, p in matches:
            for f in fields:
                gh, ph = _has(g.get(f)), _has(p.get(f))
                if gh and ph:
                    ok = _agree(g[f], p[f], rel_tol)
                    counts[f]["tp" if ok else "fp"] += 1
                    counts[f]["fn"] += not ok
                elif ph:
                    counts[f]["fp"] += 1
                elif gh:
                    counts[f]["fn"] += 1
        for i, g in enumerate(g_rows):
            if i not in used_g:
                for f in fields:
                    counts[f]["fn"] += _has(g.get(f))
        for j, p in enumerate(p_rows):
            if j not in used_p:
                for f in fields:
                    counts[f]["fp"] += _has(p.get(f))
    rows = []
    for f, c in counts.items():
        prec = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else float("nan")
        rec = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec and not math.isnan(prec + rec) else float("nan")
        rows.append({"field": f, **c, "precision": prec, "recall": rec, "f1": f1})
    per_field = pd.DataFrame(rows)
    tp, fp, fn = (per_field[k].sum() for k in ("tp", "fp", "fn"))
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    summary = {"papers": int(gold["paper_id"].nunique()), "gold_rows": len(gold), "rows_matched": rows_matched,
               "rows_missed": rows_missed, "rows_spurious": rows_spurious, "precision": prec, "recall": rec,
               "f1": 2 * prec * rec / (prec + rec) if prec + rec else float("nan")}
    return per_field, summary


def annotation_template(pred: pd.DataFrame, n_papers: int = 30, seed: int = 0,
                        all_paper_ids: list[str] | None = None) -> pd.DataFrame:
    """Extracted rows of ``n_papers`` random papers, with a link column, ready to correct by hand.

    Sample from ``all_paper_ids`` (every ingested paper) so papers where extraction found nothing are
    included too; they get one blank row to fill in. Otherwise recall would be overestimated.
    """
    papers = pd.Series(sorted(set(all_paper_ids) if all_paper_ids else set(pred["paper_id"].dropna())))
    chosen = set(papers.sample(n=min(n_papers, len(papers)), random_state=seed))
    tmpl = pred[pred["paper_id"].isin(chosen)].copy()
    empty = sorted(chosen - set(tmpl["paper_id"]))
    if empty:
        tmpl = pd.concat([tmpl, pd.DataFrame({"paper_id": empty, "formulation_id": [f"{p}_gold_0" for p in empty]})],
                         ignore_index=True)
    tmpl = tmpl.sort_values(["paper_id", "formulation_id"])
    tmpl.insert(2, "paper_link", tmpl["paper_id"].map(
        lambda p: f"https://europepmc.org/article/PMC/{p}" if str(p).startswith("PMC") else ""))
    return tmpl
