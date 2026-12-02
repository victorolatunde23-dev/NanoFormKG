from nanoformkg.graph.builder import (KnowledgeGraphBuilder, load_graph, property_bin, save_graph, triples,
                                      without_relations)
from nanoformkg.graph.neo4j_export import to_cypher
from nanoformkg.graph.queries import component_summary, formulation_table, formulations_for


def _one():
    return KnowledgeGraphBuilder().add_formulations([{
        "formulation_id": "F1", "paper_id": "P1", "drug": "Curcumin", "polymer": "PLGA", "surfactant": "PVA",
        "method": "Nanoprecipitation", "size_nm": 150.0, "pdi": 0.12, "zeta_mv": -20.0, "ee_pct": 85.0}])


def test_schema_nodes_and_relations():
    b = _one()
    s = b.stats()
    assert s["node_types"] == {"Formulation": 1, "Drug": 1, "Polymer": 1, "Surfactant": 1, "Method": 1,
                               "Property": 4, "Paper": 1}
    assert set(s["relations"]) == {"CONTAINS_DRUG", "LOADED_IN", "USES_POLYMER", "USES_SURFACTANT", "PREPARED_BY",
                                   "ACHIEVES_SIZE", "ACHIEVES_PDI", "ACHIEVES_ZETA", "ACHIEVES_EE", "REPORTED_IN"}
    g = b.build()
    assert g.has_edge("Drug:Curcumin", "Formulation:F1")  # (Curcumin)-[:LOADED_IN]->(F1)
    assert g["Formulation:F1"]["Property:EE:85-100%"]["ACHIEVES_EE"]["value"] == 85.0


def test_property_bins():
    assert property_bin("size_nm", 150) == "Size:150-200nm"
    assert property_bin("pdi", 0.05) == "PDI:0-0.1"
    assert property_bin("zeta_mv", -40) == "Zeta:-100--30mV"


def test_no_duplicate_edges():
    b = _one()
    b.add_formulation({"formulation_id": "F1", "drug": "Curcumin"})
    assert b.stats()["relations"]["CONTAINS_DRUG"] == 1


def test_roundtrip_and_triples(tmp_path, kg):
    p = save_graph(kg, tmp_path / "kg.json")
    g2 = load_graph(p)
    assert g2.number_of_nodes() == kg.number_of_nodes() and g2.number_of_edges() == kg.number_of_edges()
    assert all(r != "LOADED_IN" for _, r, _ in triples(kg))


def test_without_relations_removes_targets(kg):
    h = without_relations(kg)
    assert not any(d["type"] == "Property" for _, d in h.nodes(data=True))
    assert not any(d["relation"].startswith("ACHIEVES") for _, _, d in h.edges(data=True))


def test_queries(kg):
    fs = formulations_for(kg, "Drug", "Curcumin")
    assert fs and all(f.startswith("Formulation:") for f in fs)
    tab = formulation_table(kg, fs)
    assert set(tab.drug) == {"Curcumin"}
    summ = component_summary(kg, "Curcumin")
    assert summ["n"].sum() == len(fs)


def test_cypher():
    stmts = to_cypher(_one().build())
    assert any("MERGE (n:Drug" in s for s in stmts)
    assert any("[r:LOADED_IN]" in s for s in stmts)
