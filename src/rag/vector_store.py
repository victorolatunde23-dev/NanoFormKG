"""Vector stores: FAISS, ChromaDB, or an in-memory NumPy index (fallback). All use cosine similarity
on normalised vectors."""

from __future__ import annotations

import numpy as np

from ..utils import has_module, optional_import


class NumpyStore:
    def __init__(self):
        self.vecs = None
        self.docs: list[dict] = []

    def add(self, vecs: np.ndarray, docs: list[dict]):
        self.vecs = vecs if self.vecs is None else np.vstack([self.vecs, vecs])
        self.docs.extend(docs)

    def search(self, q: np.ndarray, k: int = 5) -> list[tuple[dict, float]]:
        if self.vecs is None or not len(self.docs):
            return []
        sims = self.vecs @ q
        order = np.argsort(-sims)[:k]
        return [(self.docs[i], float(sims[i])) for i in order]


class FaissStore(NumpyStore):
    def __init__(self):
        super().__init__()
        self.faiss = optional_import("faiss", "rag")
        self.index = None

    def add(self, vecs, docs):
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(np.ascontiguousarray(vecs, dtype=np.float32))
        self.docs.extend(docs)

    def search(self, q, k=5):
        if self.index is None:
            return []
        D, I = self.index.search(np.ascontiguousarray(q[None], dtype=np.float32), k)
        return [(self.docs[i], float(d)) for d, i in zip(D[0], I[0]) if i >= 0]


class ChromaStore:
    def __init__(self, collection: str = "nanoformkg", path: str | None = None):
        chromadb = optional_import("chromadb", "rag")
        client = chromadb.PersistentClient(path=path) if path else chromadb.Client()
        self.col = client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        self.docs: list[dict] = []

    def add(self, vecs, docs):
        start = len(self.docs)
        self.col.add(ids=[str(start + i) for i in range(len(docs))], embeddings=vecs.tolist(),
                     documents=[d["text"] for d in docs])
        self.docs.extend(docs)

    def search(self, q, k=5):
        r = self.col.query(query_embeddings=[q.tolist()], n_results=min(k, len(self.docs)))
        return [(self.docs[int(i)], 1.0 - float(d)) for i, d in zip(r["ids"][0], r["distances"][0])]


def build_vector_store(kind: str = "auto"):
    if kind == "faiss" or (kind == "auto" and has_module("faiss")):
        return FaissStore()
    if kind == "chroma":
        return ChromaStore()
    return NumpyStore()
