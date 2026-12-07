"""Graph-RAG pipeline.

    User question -> entity linking -> KG retrieval (facts about matched drugs/polymers/...)
                  -> vector retrieval of literature passages -> LLM answer grounded in both.

The answer comes from the main open-weight model; a second model (the evidence grounder) then checks
each claim in the answer against the retrieved evidence and unsupported claims are listed under the
answer. ``llm`` may be a ``ChatClient`` or a plain ``(system, prompt) -> text`` callable.

Without an LLM (no model server / ``llm=None``) it returns a structured, evidence-only answer, so the
pipeline is usable offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from ..graph.queries import component_summary, formulation_table, formulations_for
from ..ner.rule_ner import RuleBasedNER
from ..schema import Paper
from ..utils import get_logger
from .embedder import build_embedder
from .vector_store import build_vector_store

log = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are a nanoparticle formulation scientist answering questions from a knowledge graph built "
    "from the literature. Use only the provided graph facts and passages. Cite papers by their ids in "
    "square brackets. If the evidence is insufficient, say so and state what data would be needed."
)


def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size])
        i += size - overlap
    return out


CHECK_SYSTEM = ("You audit answers for unsupported claims. A claim is supported only if the evidence "
                "states it. Answer with JSON only.")
CHECK_PROMPT = """List each factual claim in the ANSWER and say whether the EVIDENCE supports it.
For supported claims give the shortest supporting quote from the evidence.

ANSWER:
{answer}

EVIDENCE:
{evidence}"""
CHECK_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {
        "type": "object",
        "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"},
                       "quote": {"type": ["string", "null"]}},
        "required": ["claim", "supported", "quote"], "additionalProperties": False}}},
    "required": ["claims"], "additionalProperties": False,
}


def _call(llm, system: str, prompt: str) -> str:
    return llm.chat(system, prompt) if hasattr(llm, "chat") else llm(system, prompt)


@dataclass
class RAGAnswer:
    question: str
    answer: str
    entities: list[str]
    graph_facts: list[str]
    passages: list[dict]
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    claims: list[dict] = field(default_factory=list)  # grounder's per-claim check of the answer


class GraphRAG:
    def __init__(self, graph: nx.MultiDiGraph, embedder=None, vector_store=None,
                 llm=None, top_k: int = 5, checker=None):
        self.g = graph
        self.embedder = embedder or build_embedder(None)
        self.store = vector_store or build_vector_store("numpy")
        self.llm = llm
        self.checker = checker
        self.top_k = top_k
        self.ner = RuleBasedNER()

    # ---------- indexing ----------
    def index_papers(self, papers: list[Paper]) -> int:
        docs = []
        for p in papers:
            body = " ".join(filter(None, [p.title, p.abstract, p.full_text]))
            for j, ch in enumerate(chunk_text(body)):
                docs.append({"paper_id": p.paper_id, "chunk": j, "title": p.title, "text": ch})
        self.index_documents(docs)
        return len(docs)

    def index_documents(self, docs: list[dict]) -> None:
        if not docs:
            return
        texts = [d["text"] for d in docs]
        if hasattr(self.embedder, "vec") and not hasattr(self.embedder.vec, "vocabulary_"):
            self.embedder.fit(texts)
        self.store.add(self.embedder.embed_documents(texts), docs)

    # ---------- retrieval ----------
    def link_entities(self, question: str) -> list[tuple[str, str]]:
        label_to_type = {"DRUG": "Drug", "POLYMER": "Polymer", "SURFACTANT": "Surfactant", "METHOD": "Method"}
        out = []
        for e in self.ner.extract(question):
            t = label_to_type.get(e.label)
            if t and f"{t}:{e.normalized}" in self.g and (t, e.normalized) not in out:
                out.append((t, e.normalized))
        return out

    def graph_retrieve(self, entities: list[tuple[str, str]], max_rows: int = 25) -> tuple[list[str], pd.DataFrame]:
        facts: list[str] = []
        fids: list[str] = []
        for t, name in entities:
            fs = formulations_for(self.g, t, name)
            fids.extend(fs)
            facts.append(f"{t} {name} appears in {len(fs)} formulations in the graph.")
            if t == "Drug":
                summ = component_summary(self.g, name)
                for _, r in summ.head(8).iterrows():
                    stats = ", ".join(f"{k.replace('mean_', 'mean ')}={r[k]:.2f}" for k in r.index
                                      if k.startswith("mean_") and pd.notna(r[k]))
                    facts.append(f"{name} + {r['polymer']}: {int(r['n'])} formulations; {stats}")
        # Intersect when several components are named (e.g. "curcumin in PLGA").
        if len(entities) > 1:
            sets = [set(formulations_for(self.g, t, n)) for t, n in entities]
            inter = set.intersection(*sets)
            facts.append(f"{len(inter)} formulations contain all of: {', '.join(n for _, n in entities)}.")
            fids = sorted(inter) or fids
        table = formulation_table(self.g, list(dict.fromkeys(fids))[:max_rows]) if fids else pd.DataFrame()
        return facts, table

    def vector_retrieve(self, question: str) -> list[dict]:
        q = self.embedder.embed_query(question)
        return [{**d, "score": s} for d, s in self.store.search(np.asarray(q, dtype=np.float32), self.top_k)]

    # ---------- generation ----------
    def build_prompt(self, question: str, facts: list[str], table: pd.DataFrame, passages: list[dict]) -> str:
        cols = [c for c in ["formulation_id", "paper_id", "drug", "polymer", "surfactant", "method",
                            "size_nm", "pdi", "zeta_mv", "ee_pct"] if c in table]
        tbl = table[cols].to_csv(index=False) if len(table) else "(no matching formulations)"
        ps = "\n\n".join(f"[{p['paper_id']}] {p['text']}" for p in passages) or "(no passages)"
        fs = "\n".join(f"- {f}" for f in facts) or "(no graph facts)"
        return (f"QUESTION: {question}\n\nKNOWLEDGE GRAPH FACTS:\n{fs}\n\nMATCHING FORMULATIONS (CSV):\n{tbl}\n"
                f"\nLITERATURE PASSAGES:\n{ps}\n\nAnswer the question using this evidence.")

    def ask(self, question: str) -> RAGAnswer:
        ents = self.link_entities(question)
        facts, table = self.graph_retrieve(ents)
        passages = self.vector_retrieve(question)
        claims: list[dict] = []
        if self.llm is not None:
            prompt = self.build_prompt(question, facts, table, passages)
            answer = _call(self.llm, SYSTEM_PROMPT, prompt)
            if self.checker is not None:
                claims = self.check_answer(answer, prompt)
                bad = [c["claim"] for c in claims if not c.get("supported")]
                if bad:
                    answer += "\n\n**Not supported by the retrieved evidence:**\n" + "\n".join(f"- {c}" for c in bad)
        else:
            answer = "Evidence summary (no LLM configured):\n" + "\n".join(f"- {f}" for f in facts)
            if passages:
                answer += "\nTop passages from: " + ", ".join(sorted({str(p['paper_id']) for p in passages}))
        return RAGAnswer(question, answer, [f"{t}:{n}" for t, n in ents], facts, passages, table, claims)

    def check_answer(self, answer: str, evidence: str) -> list[dict]:
        from ..llm.clients import parse_json_response
        try:
            if hasattr(self.checker, "chat"):
                raw = self.checker.chat(CHECK_SYSTEM, CHECK_PROMPT.format(answer=answer, evidence=evidence),
                                        CHECK_SCHEMA)
            else:
                raw = self.checker(CHECK_SYSTEM, CHECK_PROMPT.format(answer=answer, evidence=evidence))
            data = parse_json_response(raw)
            return [c for c in (data.get("claims") or []) if isinstance(c, dict)]
        except Exception as exc:  # the answer is still useful without the check
            log.warning("Answer check failed: %s", exc)
            return []
