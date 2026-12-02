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
    models = [m for m in available_models() if m not in ("transformer", "tabpfn", "multitask_mlp")]
    res = benchmark(synth_df, ["pdi"], models, factory, n_splits=3)
    assert len(res) == len(models)
    assert res.pi90_coverage.between(0.7, 1.0).all() and (res.pi90_halfwidth > 0).all()


def test_benchmark_skips_broken_model(synth_df, factory, monkeypatch):
    from nanoformkg.prediction import cv
    real = cv.make_model

    def fake(name, rs=42):
        if name == "broken":
            raise RuntimeError("weights not available")
        return real(name, rs)

    monkeypatch.setattr(cv, "make_model", fake)
    res = benchmark(synth_df, ["pdi"], ["random_forest", "broken"], factory, n_splits=3)
    assert list(res.model) == ["random_forest"]


def test_log_size_and_conformal_coverage(synth_df, factory):
    r = cross_validate(synth_df, "size_nm", "random_forest", factory, n_splits=5)
    assert 0.75 <= r["pi90_coverage"] <= 1.0
    assert (r["oof_pred"] >= 1).all()


@pytest.mark.optional
@pytest.mark.skipif("multitask_mlp" not in available_models(), reason="torch not installed")
def test_multitask(synth_df, factory):
    from nanoformkg.prediction.cv import cross_validate_multitask
    res = cross_validate_multitask(synth_df, ["size_nm", "pdi", "zeta_mv", "ee_pct"], factory, n_splits=3)
    assert [r["target"] for r in res] == ["size_nm", "pdi", "zeta_mv", "ee_pct"]
    assert all(r["n"] > 100 for r in res)
    by = {r["target"]: r for r in res}
    assert by["zeta_mv"]["r2_mean"] > 0.5  # strong signal in synthetic data


@pytest.mark.optional
@pytest.mark.skipif("transformer" not in available_models(), reason="torch not installed")
def test_transformer_regressor(synth_df, factory):
    from nanoformkg.prediction.models import TransformerRegressor
    f = factory()
    X = f.fit_transform(synth_df)
    m = TransformerRegressor(epochs=3).fit(X, synth_df.size_nm.to_numpy())
    assert m.predict(X[:5]).shape == (5,)


def test_predictor_ranges(synth_df, factory, tmp_path):
    p = FormulationPredictor(factory(), "random_forest", n_ensemble=3).fit(synth_df)
    out = p.predict(synth_df.head(10))
    for t in ("size_nm", "pdi", "zeta_mv", "ee_pct"):
        assert {f"pred_{t}", f"lo_{t}", f"hi_{t}", f"std_{t}"} <= set(out.columns)
        assert (out[f"lo_{t}"] <= out[f"pred_{t}"]).all() and (out[f"pred_{t}"] <= out[f"hi_{t}"]).all()
    assert out.pred_pdi.between(0, 1).all() and out.pred_ee_pct.between(0, 100).all()
    # size interval is multiplicative (log scale)
    r = out.iloc[0]
    assert abs(r.hi_size_nm / r.pred_size_nm - r.pred_size_nm / r.lo_size_nm) < 1e-6
    p.save(tmp_path / "p.pkl")
    assert len(FormulationPredictor.load(tmp_path / "p.pkl").predict(synth_df.head(1)).columns) == 16
