import numpy as np
import pytest

from nanoformkg.chemistry.embeddings import ChemicalEmbedder
from nanoformkg.graph.builder import without_relations
from nanoformkg.kge.spectral import spectral_embeddings
from nanoformkg.prediction.cv import benchmark, cross_validate
from nanoformkg.prediction.features import FusionFeaturizer
from nanoformkg.prediction.models import available_models
from nanoformkg.prediction.predictor import FormulationPredictor


@pytest.fixture(scope="module")
def factory(synth_df, kg):
    kge = spectral_embeddings(without_relations(kg), 16)
    names = set(synth_df.drug) | set(synth_df.polymer) | set(synth_df.surfactant.dropna())
    chem = ChemicalEmbedder(backend="hashed").embed_names(names)
    return lambda: FusionFeaturizer(chem, kge, chem_pca_dim=8)


def test_fusion_shapes(synth_df, factory):
    f = factory()
    X = f.fit_transform(synth_df)
    assert X.shape[0] == len(synth_df)
    assert X.shape[1] == len(f.feature_names_)
    assert any(n.startswith("chem_") for n in f.feature_names_)
    assert any(n.startswith("kge_") for n in f.feature_names_)
    assert "polymer_conc_mg" in f.feature_names_
    assert not np.isnan(X).any()


def test_cv_five_fold(synth_df, factory):
    r = cross_validate(synth_df, "size_nm", "random_forest", factory, n_splits=5)
    assert r["n"] == synth_df.size_nm.notna().sum()
    assert not np.isnan(r["oof_pred"]).any()
    assert r["r2_mean"] > 0.5  # synthetic data has a learnable signal
    assert {"mae_mean", "rmse_mean", "r2_mean"} <= set(r)


def test_group_kfold(synth_df, factory):
    r = cross_validate(synth_df, "ee_pct", "random_forest", factory, group_col="paper_id")
    assert r["n"] > 0


def test_benchmark_all_models(synth_df, factory):
    models = [m for m in available_models() if m != "transformer"]
    res = benchmark(synth_df, ["pdi"], models, factory, n_splits=3)
    assert len(res) == len(models)


@pytest.mark.optional
@pytest.mark.skipif("transformer" not in available_models(), reason="torch not installed")
def test_transformer_regressor(synth_df, factory):
    from nanoformkg.prediction.models import TransformerRegressor
    f = factory()
    X = f.fit_transform(synth_df)
    m = TransformerRegressor(epochs=3).fit(X, synth_df.size_nm.to_numpy())
    assert m.predict(X[:5]).shape == (5,)


def test_predictor_ranges(synth_df, factory, tmp_path):
    p = FormulationPredictor(factory(), "random_forest").fit(synth_df)
    out = p.predict(synth_df.head(10))
    assert set(out.columns) == {"pred_size_nm", "pred_pdi", "pred_zeta_mv", "pred_ee_pct"}
    assert out.pred_pdi.between(0, 1).all() and out.pred_ee_pct.between(0, 100).all()
    p.save(tmp_path / "p.pkl")
    assert FormulationPredictor.load(tmp_path / "p.pkl").predict(synth_df.head(1)).shape == (1, 4)
