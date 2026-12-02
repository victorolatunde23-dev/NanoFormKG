import pytest

from nanoformkg.ingestion.pdf_loader import extract_text, ingest_pdf, load_pdf, parse_sections
from nanoformkg.utils import has_module

pytestmark = pytest.mark.skipif(not has_module("pymupdf") and not has_module("fitz"), reason="PyMuPDF missing")


@pytest.fixture
def pdf_path(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    text = ("Curcumin loaded PLGA nanoparticles for oral delivery\n\nAbstract\n"
            "Curcumin-loaded PLGA nanoparticles were prepared by nanoprecipitation. Size was 150 nm.\n\n"
            "Keywords: PLGA; curcumin\n\n1. Introduction\nNanoparticles are useful.")
    page.insert_text((72, 72), text, fontsize=10)
    p = tmp_path / "paper.pdf"
    doc.save(str(p))
    return p


def test_load_and_extract_text(pdf_path):
    pdf = load_pdf(pdf_path)
    text = extract_text(pdf)
    pdf.close()
    assert "Curcumin" in text and "nanoprecipitation" in text


def test_parse_sections():
    text = "Some PLGA nanoparticle title for testing here\nAbstract\nThis is the abstract text.\nIntroduction\nBody."
    s = parse_sections(text)
    assert s["title"].startswith("Some PLGA")
    assert s["abstract"] == "This is the abstract text."


def test_ingest_pdf_writes_record(pdf_path, tmp_path):
    paper, tables = ingest_pdf(pdf_path, tmp_path / "text", tmp_path / "tables", table_backends=["pdfplumber"])
    assert len(paper.paper_id) == 12
    assert "nanoprecipitation" in paper.abstract
    assert (tmp_path / "text" / f"{paper.paper_id}.json").exists()
