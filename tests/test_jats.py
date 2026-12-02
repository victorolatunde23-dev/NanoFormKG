from unittest.mock import MagicMock

from nanoformkg.extraction.table_normalizer import normalize_table_dir
from nanoformkg.ingestion.collector import download_fulltext
from nanoformkg.ingestion.pdf_loader import ingest_file

JATS = """<?xml version="1.0" encoding="UTF-8"?>
<article xmlns:xlink="http://www.w3.org/1999/xlink" article-type="research-article">
 <front><article-meta>
  <article-id pub-id-type="pmcid">PMC123</article-id>
  <article-id pub-id-type="doi">10.1000/xyz</article-id>
  <title-group><article-title>Paclitaxel-loaded <italic>PLGA</italic> nanoparticles</article-title></title-group>
  <pub-date><year>2024</year></pub-date>
  <abstract><p>We prepared PLGA nanoparticles of curcumin and paclitaxel by nanoprecipitation.</p></abstract>
 </article-meta></front>
 <body>
  <sec><title>Results</title><p>The particle size was 150 nm.</p>
   <table-wrap id="t1"><label>Table 1</label>
    <caption><p>Characterisation of paclitaxel-loaded PLGA nanoparticles stabilised with PVA.</p></caption>
    <table>
     <thead>
      <tr><th rowspan="2">Code</th><th colspan="3">Characterisation</th></tr>
      <tr><th>Size (nm)</th><th>PDI</th><th>EE (%)</th></tr>
     </thead>
     <tbody>
      <tr><td>F1</td><td>152.3 ± 4.1</td><td>0.12</td><td>85.4</td></tr>
      <tr><td>F2</td><td>201 ± 6</td><td>0.21</td><td>72</td></tr>
     </tbody>
    </table>
   </table-wrap>
  </sec>
 </body>
</article>"""


def test_parse_jats_and_normalise(tmp_path):
    src = tmp_path / "PMC123.xml"
    src.write_text(JATS, encoding="utf-8")
    paper, tables = ingest_file(src, tmp_path / "text", tmp_path / "tables")
    assert paper.paper_id == "PMC123" and paper.doi == "10.1000/xyz" and paper.year == 2024
    assert paper.title == "Paclitaxel-loaded PLGA nanoparticles"
    assert "nanoprecipitation" in paper.abstract and "150 nm" in paper.full_text
    assert len(tables) == 1
    assert list(tables[0].columns) == ["Code", "Characterisation Size (nm)", "PDI", "EE (%)"]
    assert (tmp_path / "tables" / "PMC123_t0.caption.txt").exists()

    df = normalize_table_dir(tmp_path / "tables", tmp_path / "text")
    assert list(df.formulation_id) == ["PMC123_t0_F1", "PMC123_t0_F2"]
    assert list(df.size_nm) == [152.3, 201.0] and list(df.ee_pct) == [85.4, 72.0]
    # the caption names paclitaxel, so it wins over curcumin in the abstract
    assert set(df.drug) == {"Paclitaxel"} and set(df.polymer) == {"PLGA"} and set(df.surfactant) == {"PVA"}
    assert set(df.method) == {"Nanoprecipitation"}  # from the abstract


def test_download_fulltext_skips_missing(tmp_path):
    ok = MagicMock(ok=True, content=JATS.encode(), status_code=200)
    missing = MagicMock(ok=False, content=b"", status_code=404)
    session = MagicMock()
    session.headers = {}
    session.get.side_effect = [ok, missing]
    recs = [{"pmcid": "PMC123"}, {"pmcid": "PMC999"}, {"pmid": "1"}]
    saved = download_fulltext(recs, tmp_path, delay_s=0, session=session)
    assert [p.name for p in saved] == ["PMC123.xml"]
    assert "User-Agent" in session.headers
    assert "fullTextXML" in session.get.call_args_list[0].args[0]
