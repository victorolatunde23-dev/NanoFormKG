"""PyKEEN knowledge graph embeddings: TransE, RotatE, ComplEx at several dimensions, with comparison.

Example:
    results = compare_models(g, models=["TransE", "RotatE", "ComplEx"], dims=[128, 256, 512])
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from ..graph.builder import triples
from ..utils import get_logger, optional_import
from .store import EmbeddingStore

log = get_logger(__name__)


def _factory(g: nx.MultiDiGraph):
    pykeen_triples = optional_import("pykeen.triples", "kge")
    arr = np.array(triples(g), dtype=str)
    return pykeen_triples.TriplesFactory.from_labeled_triples(arr)


def train_kge(g: nx.MultiDiGraph, model: str = "TransE", dim: int = 128, epochs: int = 100,
              random_seed: int = 42, out_dir: str | Path | None = None) -> EmbeddingStore:
    """Train one PyKEEN model and return entity embeddings + link-prediction metrics."""
    pipeline = optional_import("pykeen.pipeline", "kge").pipeline
    tf = _factory(g)
    training, testing, validation = tf.split([0.8, 0.1, 0.1], random_state=random_seed)
    # ComplEx/RotatE use complex embeddings: PyKEEN's embedding_dim is the complex dimension.
    result = pipeline(training=training, testing=testing, validation=validation, model=model,
                      model_kwargs={"embedding_dim": dim}, training_kwargs={"num_epochs": epochs},
                      random_seed=random_seed)
    emb = result.model.entity_representations[0](indices=None).detach().cpu().numpy()
    if np.iscomplexobj(emb):
        emb = np.concatenate([emb.real, emb.imag], axis=-1)
    emb = emb.reshape(emb.shape[0], -1).astype(np.float32)
    vectors = {label: emb[idx] for label, idx in training.entity_to_id.items()}
    mr = result.metric_results
    metrics = {
        "mrr": float(mr.get_metric("both.realistic.inverse_harmonic_mean_rank")),
        "hits@1": float(mr.get_metric("both.realistic.hits_at_1")),
        "hits@3": float(mr.get_metric("both.realistic.hits_at_3")),
        "hits@10": float(mr.get_metric("both.realistic.hits_at_10")),
    }
    store = EmbeddingStore(vectors, method=f"{model}-{dim}", metrics=metrics)
    if out_dir:
        store.save(Path(out_dir) / f"kge_{model.lower()}_{dim}.pkl")
    return store


def compare_models(g: nx.MultiDiGraph, models=("TransE", "RotatE", "ComplEx"), dims=(128, 256, 512),
                   epochs: int = 100, out_dir: str | Path | None = None) -> pd.DataFrame:
    rows = []
    for m in models:
        for d in dims:
            log.info("Training %s dim=%d", m, d)
            store = train_kge(g, m, d, epochs, out_dir=out_dir)
            rows.append({"model": m, "dim": d, **store.metrics})
    df = pd.DataFrame(rows).sort_values("mrr", ascending=False)
    if out_dir:
        df.to_csv(Path(out_dir) / "kge_comparison.csv", index=False)
    return df
