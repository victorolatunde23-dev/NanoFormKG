"""Text embedders: SentenceTransformers (bge-large-en, e5-large-v2) or a TF-IDF fallback."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..utils import has_module, optional_import


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5"):
        st = optional_import("sentence_transformers", "rag")
        self.model = st.SentenceTransformer(model_name)
        self.is_e5 = "e5" in model_name.lower()
        self.is_bge = "bge" in model_name.lower()

    def fit(self, texts):
        return self

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if self.is_e5:
            texts = [f"passage: {t}" for t in texts]
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        if self.is_e5:
            text = f"query: {text}"
        elif self.is_bge:
            text = f"Represent this sentence for searching relevant passages: {text}"
        return np.asarray(self.model.encode([text], normalize_embeddings=True)[0], dtype=np.float32)


class TfidfEmbedder:
    """Offline fallback. Must be ``fit`` on the corpus before use."""

    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)

    def fit(self, texts):
        self.vec.fit(texts)
        return self

    def _norm(self, m):
        m = m.toarray().astype(np.float32)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.maximum(n, 1e-12)

    def embed_documents(self, texts):
        return self._norm(self.vec.transform(texts))

    def embed_query(self, text):
        return self._norm(self.vec.transform([text]))[0]


def build_embedder(name: str | None = None):
    if name and name != "tfidf" and has_module("sentence_transformers"):
        return SentenceTransformerEmbedder(name)
    return TfidfEmbedder()
