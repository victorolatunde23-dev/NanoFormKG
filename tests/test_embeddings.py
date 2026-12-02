import numpy as np
import pytest

from nanoformkg.chemistry.embeddings import ChemicalEmbedder, load_embeddings, save_embeddings
from nanoformkg.chemistry.smiles import SmilesResolver
from nanoformkg.graph.builder import without_relations
from nanoformkg.kge.spectral import spectral_embeddings
from nanoformkg.kge.store import EmbeddingStore
from nanoformkg.utils import has_module


def test_spectral_store(kg, tmp_path):
    store = spectral_embeddings(without_relations(kg), dim=16)
    assert store.dim == 16
    assert "Curcumin" in store.drug_vector and "PLGA" in store.polymer_vector
    assert len(store.formulation_vector) == 200
    assert np.all(store.get("Drug", "Unknown") == 0)
    store.save(tmp_path / "kge.pkl")
    assert EmbeddingStore.load(tmp_path / "kge.pkl").dim == 16


def test_smiles_local_offline():
    r = SmilesResolver(use_pubchem=False)
    assert r.resolve("Ibuprofen") == "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"
    assert r.resolve("NotAChemical") is None


def test_hashed_chem_embeddings(tmp_path):
    emb = ChemicalEmbedder(backend="hashed").embed_names(["Curcumin", "PLGA", "Doxorubicin"])
    assert set(emb) == {"Curcumin", "PLGA", "Doxorubicin"}
    assert emb["Curcumin"].shape == (768,)
    assert not np.allclose(emb["Curcumin"], emb["Doxorubicin"])
    save_embeddings(emb, tmp_path / "drug_embeddings.pkl")
    assert set(load_embeddings(tmp_path / "drug_embeddings.pkl")) == set(emb)


@pytest.mark.optional
@pytest.mark.skipif(not has_module("pykeen"), reason="pykeen not installed")
def test_pykeen_transe(kg):
    from nanoformkg.kge.pykeen_models import train_kge
    store = train_kge(kg, "TransE", dim=16, epochs=2)
    assert store.dim == 16 and "mrr" in store.metrics
