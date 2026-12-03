from pathlib import Path

import cv2
import pytest

from reqrag.ingest import (
    TesseractOCR,
    expand_paths,
    load_document,
    load_documents,
    make_doc_id,
)
from reqrag.ingest.ocr import OcrResult
from reqrag.ingest.pdf import is_scanned_page


class FakeOCR:
    """Stands in for Tesseract so routing logic can be tested without the binary."""

    def __init__(self):
        self.calls = 0

    def ocr_image(self, image):
        self.calls += 1
        return OcrResult(
            text="Patients must be able to book online.", confidence=88.0, word_count=7
        )


def test_make_doc_id():
    assert make_doc_id("Data/Client Brief (v2).PDF") == "client_brief_v2"


def test_is_scanned_page():
    assert is_scanned_page("")
    assert is_scanned_page("  12  ")
    assert not is_scanned_page("The portal should respond within two seconds for most requests.")


def test_digital_pdf_uses_text_layer(digital_pdf):
    ocr = FakeOCR()
    doc = load_document(digital_pdf, ocr=ocr)
    assert ocr.calls == 0
    assert [p.method for p in doc.pages] == ["text", "text"]
    assert "book appointments online" in doc.pages[0].text
    assert "2 seconds" in doc.pages[1].text


def test_scanned_pdf_is_routed_to_ocr(scanned_pdf):
    ocr = FakeOCR()
    doc = load_document(scanned_pdf, ocr=ocr, dpi=100)
    assert ocr.calls == 2
    assert doc.ocr_pages == [1, 2]
    assert doc.pages[0].ocr_confidence == 88.0


def test_scanned_pdf_without_ocr_is_skipped(scanned_pdf):
    doc = load_document(scanned_pdf, ocr=None)
    assert all(p.text == "" for p in doc.pages)


def test_text_and_markdown_loader(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text("# Notes\n\nUsers want exports.\fPage two text.", encoding="utf-8")
    doc = load_document(md)
    assert doc.doc_id == "notes"
    assert [p.number for p in doc.pages] == [1, 2]
    assert doc.pages[1].text == "Page two text."


def test_docx_loader_marks_headings(tmp_path):
    import docx

    word = docx.Document()
    word.add_heading("Scope", level=1)
    word.add_paragraph("The portal shall support online booking.")
    table = word.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Priority"
    table.rows[0].cells[1].text = "High"
    path = tmp_path / "brief.docx"
    word.save(str(path))

    doc = load_document(path)
    assert doc.pages[0].text.startswith("# Scope")
    assert "online booking" in doc.pages[0].text
    assert "Priority | High" in doc.pages[0].text


def test_image_loader_uses_ocr(tmp_path, text_page_image):
    path = tmp_path / "scan.png"
    cv2.imwrite(str(path), text_page_image)
    doc = load_document(path, ocr=FakeOCR())
    assert doc.pages[0].method == "ocr"


def test_image_without_ocr_raises(tmp_path, text_page_image):
    path = tmp_path / "scan.png"
    cv2.imwrite(str(path), text_page_image)
    with pytest.raises(RuntimeError):
        load_document(path, ocr=None)


def test_unsupported_suffix(tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Unsupported"):
        load_document(path)


def test_expand_paths_and_unique_ids(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "notes.txt").write_text("one", encoding="utf-8")
    (tmp_path / "b" / "notes.txt").write_text("two", encoding="utf-8")
    (tmp_path / "a" / "ignored.xyz").write_text("x", encoding="utf-8")
    assert len(expand_paths([tmp_path / "a"])) == 1
    docs = load_documents([tmp_path / "a", tmp_path / "b"])
    assert [d.doc_id for d in docs] == ["notes", "notes_2"]
    with pytest.raises(FileNotFoundError):
        expand_paths([tmp_path / "missing.txt"])


@pytest.mark.tesseract
def test_tesseract_reads_a_rotated_scan(scanned_pdf):
    # 300 DPI matches the OCR evaluation. Different Tesseract builds (e.g. Ubuntu's apt package vs
    # the Windows 5.5 build) misread different words, so require most key words rather than one.
    doc = load_document(scanned_pdf, ocr=TesseractOCR(), dpi=300)
    page1 = doc.pages[0]
    assert page1.method == "ocr"
    text = page1.text.lower()
    keywords = ["project", "overview", "portal", "appointments", "patients"]
    assert sum(word in text for word in keywords) >= 4, text
    assert page1.ocr_confidence is not None and page1.ocr_confidence > 60
    assert page1.skew_angle is not None and abs(page1.skew_angle - 2.5) <= 1.0


@pytest.mark.tesseract
def test_tesseract_on_image_file(tmp_path, text_page_image):
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), text_page_image)
    doc = load_document(Path(path), ocr=TesseractOCR())
    assert "reminder" in doc.pages[0].text.lower()
