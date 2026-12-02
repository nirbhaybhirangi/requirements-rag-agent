"""PDF loading: digital text via pdfplumber, scanned pages routed to OCR."""

from __future__ import annotations

import logging
from pathlib import Path

import pdfplumber

from .base import Document, Page, make_doc_id
from .ocr import TesseractOCR, render_pdf_page

logger = logging.getLogger(__name__)

# A page with fewer extractable characters than this is treated as a scan.
MIN_TEXT_CHARS = 40


def is_scanned_page(text: str | None, min_chars: int = MIN_TEXT_CHARS) -> bool:
    """A page is "scanned" when its text layer is (almost) empty."""
    return len((text or "").strip()) < min_chars


def load_pdf(
    path: str | Path,
    ocr: TesseractOCR | None = None,
    dpi: int = 300,
    min_chars: int = MIN_TEXT_CHARS,
    force_ocr: bool = False,
) -> Document:
    """Extract every page of a PDF, OCR-ing pages that have no usable text layer."""
    path = Path(path)
    doc = Document(doc_id=make_doc_id(path), path=str(path))
    with pdfplumber.open(path) as pdf:
        texts = [page.extract_text() or "" for page in pdf.pages]

    for index, text in enumerate(texts):
        number = index + 1
        if not force_ocr and not is_scanned_page(text, min_chars):
            doc.pages.append(Page(number=number, text=text.strip(), method="text"))
            continue
        if ocr is None:
            logger.warning(
                "%s page %d has no text layer and OCR is disabled; page skipped", path.name, number
            )
            doc.pages.append(Page(number=number, text="", method="none"))
            continue
        logger.info("OCR %s page %d (text layer has %d chars)", path.name, number, len(text))
        image = render_pdf_page(path, index, dpi=dpi)
        result = ocr.ocr_image(image)
        doc.pages.append(
            Page(
                number=number,
                text=result.text,
                method="ocr",
                ocr_confidence=result.confidence,
                skew_angle=result.skew_angle,
            )
        )
    return doc
