import math

import pandas as pd
from nanoformkg.extraction.table_normalizer import map_headers, normalize_table, normalize_tables
from nanoformkg.extraction.units import parse_percent, parse_size_nm, parse_value
from nanoformkg.extraction.validation import validate_dataframe, validate_record


def test_parse_value():
    assert parse_value("152.3 ± 4.1 nm") == (152.3, 4.1, "nm")
    assert parse_value("−23.5 mV")[0] == -23.5
    assert parse_size_nm("1.2 µm") == 1200
    assert parse_percent("0.85") == 85
    assert parse_percent("85 %") == 85
    assert parse_value(None) == (None, None, "")


def test_map_headers():
    m = map_headers(["Formulation", "Particle size (nm)", "PDI", "Zeta potential (mV)", "EE (%)",
                     "Drug amount (mg)", "PLGA (mg)"])
    assert m["Particle size (nm)"] == "size_nm"
    assert m["PDI"] == "pdi"
    assert m["Zeta potential (mV)"] == "zeta_mv"
    assert m["EE (%)"] == "ee_pct"
    assert m["Drug amount (mg)"] == "drug_conc_mg"
    assert m["PLGA (mg)"] == "polymer_conc_mg"
    assert m["Formulation"] == "formulation_id"


def test_normalize_table_with_context():
    raw = pd.DataFrame({"Batch": ["F1", "F2"], "Size (nm)": ["150.2 ± 3.1", "210 ± 5"],
                        "PDI": ["0.11", "0.25"], "Zeta (mV)": ["-20.1", "-15"], "EE (%)": ["82.1 ± 1", "70"]})
    out = normalize_table(raw, "paper1", context="Doxorubicin-loaded PLGA nanoparticles by double emulsion with PVA")
    assert list(out.formulation_id) == ["paper1_t0_F1", "paper1_t0_F2"]
    assert out.loc[0, "size_nm"] == 150.2 and out.loc[1, "ee_pct"] == 70
    assert set(out.drug) == {"Doxorubicin"} and set(out.polymer) == {"PLGA"}
    assert set(out.method) == {"Double Emulsion"} and set(out.surfactant) == {"PVA"}


def test_non_formulation_table_ignored():
    raw = pd.DataFrame({"Time (h)": ["1", "2"], "Release (%)": ["10", "20"]})
    assert normalize_table(raw, "p").empty


def test_validation_rules():
    assert validate_record({"size_nm": 100, "pdi": 0.2, "zeta_mv": -30, "ee_pct": 80}) == []
    errs = validate_record({"size_nm": -5, "pdi": 1.5, "zeta_mv": 120, "ee_pct": 0})
    assert len(errs) == 4
    assert validate_record({"size_nm": None, "pdi": float("nan")}) == []


def test_validate_dataframe_blanks_bad_cells():
    df = pd.DataFrame({"size_nm": [100, -1], "pdi": [0.1, 0.2], "zeta_mv": [-10, -10], "ee_pct": [50, 150]})
    clean, report = validate_dataframe(df)
    assert len(clean) == 2 and len(report) == 1
    assert math.isnan(clean.loc[1, "size_nm"]) and math.isnan(clean.loc[1, "ee_pct"])
    assert clean.loc[1, "pdi"] == 0.2
    dropped, _ = validate_dataframe(df, drop_invalid_values=False)
    assert len(dropped) == 1


def test_normalize_tables_validates():
    raw = pd.DataFrame({"Drug": ["Curcumin"], "Polymer": ["PLGA"], "Size (nm)": ["120"], "PDI": ["1.7"]})
    df, report = normalize_tables([raw], "p")
    assert len(report) == 1 and math.isnan(df.loc[0, "pdi"])


def test_empty_cells_and_nan(tmp_path):
    # empty cells arrive as NaN (pandas 3 keeps NaN through astype(str)); must not crash
    raw = pd.DataFrame({"Formulation": ["F1", None], "Polymer": ["PLGA", float("nan")],
                        "Size (nm)": ["150", "180"], "PDI": [None, "0.2"]})
    out = normalize_table(raw, "p", context="curcumin nanoparticles")
    assert list(out.size_nm) == [150.0, 180.0]
    assert out.loc[0, "polymer"] == "PLGA" and set(out.drug) == {"Curcumin"}

    from nanoformkg.extraction.table_normalizer import normalize_table_dir
    (tmp_path / "P1_t0.csv").write_text("Code,Size (nm),PDI\nF1,150,\n,180,0.2\n", encoding="utf-8")
    df = normalize_table_dir(tmp_path)
    assert list(df.size_nm) == [150.0, 180.0]


def test_header_exclusions_and_units():
    m = map_headers(["Pore size (nm)", "λmax (nm)", "Mw (kDa)", "Hydrodynamic diameter (nm)"])
    assert m == {"Mw (kDa)": "polymer_mw_kda", "Hydrodynamic diameter (nm)": "size_nm"}
    raw = pd.DataFrame({"Code": ["A"], "Diameter (µm)": ["0.25"], "EE (%)": ["80"]})
    out = normalize_table(raw, "p")
    assert out.loc[0, "size_nm"] == 250


def test_size_plausibility():
    errs = validate_record({"size_nm": 38810})
    assert errs and "plausible" in errs[0]
    clean, report = validate_dataframe(pd.DataFrame({"formulation_id": ["a", "b"], "size_nm": [38810.0, 150.0]}))
    assert math.isnan(clean.loc[0, "size_nm"]) and clean.loc[1, "size_nm"] == 150
    assert report.loc[0, "formulation_id"] == "a"
    assert validate_record({"size_nm": 38810}, plausibility=False) == []


def test_new_condition_columns():
    from nanoformkg.extraction.units import parse_la_pct, parse_mw_kda, parse_ratio
    assert parse_ratio("1:10") == 0.1 and parse_la_pct("75:25") == 75 and parse_la_pct("0.5") == 50
    assert parse_mw_kda("24000") == 24 and parse_mw_kda("7", "Mw (kDa)") == 7 and parse_mw_kda("7000", "Mw (Da)") == 7
    raw = pd.DataFrame({"Code": ["F1"], "Drug:polymer ratio": ["1:10"], "PLGA (LA:GA)": ["50:50"],
                        "Mw (Da)": ["24000"], "Organic solvent": ["DCM"], "End group": ["acid-terminated"],
                        "Size (nm)": ["150"]})
    out = normalize_table(raw, "p", context="Curcumin PLGA nanoparticles in ethanol")
    r = out.iloc[0]
    assert (r.drug_polymer_ratio, r.la_pct, r.polymer_mw_kda) == (0.1, 50, 24)
    assert (r.organic_solvent, r.polymer_end_group) == ("Dichloromethane", "Acid")


def test_solvent_not_taken_from_abstract():
    raw = pd.DataFrame({"Code": ["F1"], "Size (nm)": ["150"]})
    out = normalize_table(raw, "p", context=["", "PLGA nanoparticles", "washed with ethanol"])
    assert pd.isna(out.loc[0, "organic_solvent"]) and out.loc[0, "polymer"] == "PLGA"


def test_enrich_ratio_and_logp():
    from nanoformkg.chemistry.descriptors import enrich_formulations

    class FakeLogP:
        def logp(self, name):
            return {"Curcumin": 3.2}.get(name)

    df = pd.DataFrame({"drug": ["Curcumin", "Unknown"], "drug_conc_mg": [5, 1], "polymer_conc_mg": [50, 0],
                       "drug_polymer_ratio": [None, None], "drug_logp": [None, 9.9]})
    out = enrich_formulations(df, FakeLogP())
    assert out.loc[0, "drug_polymer_ratio"] == 0.1 and math.isnan(out.loc[1, "drug_polymer_ratio"])
    assert out.loc[0, "drug_logp"] == 3.2 and out.loc[1, "drug_logp"] == 9.9  # existing value kept
