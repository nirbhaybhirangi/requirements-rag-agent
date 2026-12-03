"""Shared fixtures. Every document the tests need is generated on the fly."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from reqrag.ingest.ocr import find_tesseract, render_pdf_page, rotate

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "data" / "sample"


def pytest_collection_modifyitems(config, items):
    if find_tesseract() is not None:
        return
    skip = pytest.mark.skip(reason="Tesseract binary not found (set TESSERACT_CMD)")
    for item in items:
        if "tesseract" in item.keywords:
            item.add_marker(skip)


def write_text_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a simple digital PDF: one list of lines per page, '# ' lines become headings."""
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    for lines in pages:
        pdf.add_page()
        for line in lines:
            if line.startswith("# "):
                pdf.set_font("Helvetica", "B", 15)
                pdf.multi_cell(0, 9, line[2:], new_x="LMARGIN", new_y="NEXT")
            else:
                pdf.set_font("Helvetica", "", 12)
                pdf.multi_cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
    pdf.output(str(path))
    return path


def write_image_pdf(path: Path, images: list[np.ndarray], dpi: int = 150) -> Path:
    """Write an image-only PDF (no text layer), one image per A4 page."""
    from fpdf import FPDF

    pdf = FPDF(format="A4")
    tmp_files = []
    for i, image in enumerate(images):
        img_path = path.with_name(f"{path.stem}_{i}.png")
        cv2.imwrite(str(img_path), image)
        tmp_files.append(img_path)
        pdf.add_page()
        pdf.image(str(img_path), x=0, y=0, w=210, h=297)
    pdf.output(str(path))
    for f in tmp_files:
        f.unlink()
    return path


@pytest.fixture
def digital_pdf(tmp_path: Path) -> Path:
    return write_text_pdf(
        tmp_path / "brief.pdf",
        [
            [
                "# Project Overview",
                "The clinic wants an online appointment portal for its patients.",
                "Patients must be able to book appointments online.",
            ],
            [
                "# Non-functional Needs",
                "The portal should respond within 2 seconds for 95% of requests.",
            ],
        ],
    )


@pytest.fixture
def scanned_pdf(tmp_path: Path, digital_pdf: Path) -> Path:
    """Render the digital PDF, rotate each page by 2.5 degrees and save it as images only."""
    pages = [rotate(render_pdf_page(digital_pdf, i, dpi=150), 2.5) for i in range(2)]
    return write_image_pdf(tmp_path / "brief_scanned.pdf", pages)


@pytest.fixture
def text_page_image() -> np.ndarray:
    """A clean, high-contrast page image with several lines of text (rendered via a PDF)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        pdf = write_text_pdf(
            Path(tmp) / "lines.pdf",
            [
                [
                    f"Line {i}: the system shall send an SMS reminder before the visit."
                    for i in range(18)
                ]
            ],
        )
        return render_pdf_page(pdf, 0, dpi=150)
