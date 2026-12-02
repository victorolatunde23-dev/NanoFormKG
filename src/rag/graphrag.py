"""Graph-RAG pipeline.

    User question -> entity linking -> KG retrieval (facts about matched drugs/polymers/...)
                  -> vector retrieval of literature passages -> LLM answer grounded in both.

Without an LLM (no API key / ``llm=None``) it returns a structured, evidence-only answer, so the
pipeline is usable offline.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from ..graph.queries import component_summary, formulation_table, formulations_for
from ..ner.rule_ner import RuleBasedNER
from ..schema import Paper
from ..utils import get_logger, optional_import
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


def anthropic_llm(model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 4000) -> Callable[[str, str], str]:
    anthropic = optional_import("anthropic", "rag")
    client = anthropic.Anthropic()

    def call(system: str, prompt: str) -> str:
        resp = client.beta.messages.create(
            model=model, max_tokens=max_tokens, system=system,
            betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
            output_config={"effort": effort},
            messages=[{"role": "user", "content": prompt}],
        )
        if resp.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "".join(b.text for b in resp.content if b.type == "text")

    return call


@dataclass
class RAGAnswer:
    question: str
    answer: str
    entities: list[str]
    graph_facts: list[str]
    passages: list[dict]
    table: pd.DataFrame = field(default_factory=pd.DataFrame)


class GraphRAG:
    def __init__(self, graph: nx.MultiDiGraph, embedder=None, vector_store=None,
                 llm: Callable[[str, str], str] | None = None, top_k: int = 5):
        self.g = graph
        self.embedder = embedder or build_embedder(None)
        self.store = vector_store or build_vector_store("numpy")
        self.llm = llm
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
        if self.llm is not None:
            answer = self.llm(SYSTEM_PROMPT, self.build_prompt(question, facts, table, passages))
        else:
            answer = "Evidence summary (no LLM configured):\n" + "\n".join(f"- {f}" for f in facts)
            if passages:
                answer += "\nTop passages from: " + ", ".join(sorted({str(p['paper_id']) for p in passages}))
        return RAGAnswer(question, answer, [f"{t}:{n}" for t, n in ents], facts, passages, table)
