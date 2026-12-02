import numpy as np
import pytest
from nanoformkg.cli import _parse_constraint
from nanoformkg.design import DesignSpec, suggest_formulations
from nanoformkg.design.optimizer import expected_improvement, generate_candidates, prob_within
from nanoformkg.prediction.features import FusionFeaturizer
from nanoformkg.prediction.predictor import FormulationPredictor
from nanoformkg.synthetic import make_synthetic_formulations


def test_acquisition_math():
    ei = expected_improvement(np.array([50.0, 60.0, 70.0]), np.array([5.0, 5.0, 5.0]), 60.0)
    assert ei[0] < ei[1] < ei[2]
    assert expected_improvement(np.array([40.0]), np.array([1.0]), 60.0, maximize=False)[0] == pytest.approx(20, abs=0.01)
    p = prob_within(np.array([150.0, 300.0]), np.array([10.0, 10.0]), 100, 200)
    assert p[0] > 0.99 and p[1] < 0.01
    assert prob_within(np.array([0.1]), np.array([0.05]), None, 0.2)[0] > 0.95


def test_parse_constraint():
    assert _parse_constraint("size_nm:100:200") == ("size_nm", (100.0, 200.0))
    assert _parse_constraint("pdi::0.2") == ("pdi", (None, 0.2))


def test_candidates_stay_chemically_sensible():
    df = make_synthetic_formulations(200)
    cand = generate_candidates(df, DesignSpec(drug="Curcumin", fixed={"method": "Nanoprecipitation"}), n=300)
    assert (cand["drug"] == "Curcumin").all() and (cand["method"] == "Nanoprecipitation").all()
    allowed = set(df.loc[df.method == "Nanoprecipitation", "polymer"])
    assert set(cand["polymer"]) <= allowed  # no chitosan by nanoprecipitation
    assert cand[["size_nm", "ee_pct"]].isna().all().all()  # outcomes never leak into candidates


def test_suggest_formulations():
    df = make_synthetic_formulations(160)
    pred = FormulationPredictor(FusionFeaturizer(), "random_forest", ["size_nm", "pdi", "ee_pct"],
                                n_ensemble=3).fit(df)
    spec = DesignSpec(drug="Curcumin", objective="ee_pct", constraints={"size_nm": (100, 200), "pdi": (None, 0.25)})
    res = suggest_formulations(pred, df, spec, n_suggest=5, n_candidates=300)
    assert 0 < len(res) <= 5
    assert res["acquisition"].is_monotonic_decreasing
    assert res["p_constraints"].between(0, 1).all()
    assert {"novelty", "outside_data", "nearest_known", "new_combination", "lo_ee_pct", "hi_ee_pct"} <= set(res)
    assert not res["outside_data"].all()  # local perturbations should mostly stay near real data
    with pytest.raises(ValueError):
        suggest_formulations(pred, df, DesignSpec(drug="Curcumin", objective="zeta_mv"))
