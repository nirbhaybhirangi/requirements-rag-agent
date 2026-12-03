"""PDF loading: digital text via pdfplumber, scanned pages routed to OCR."""

from __future__ import annotations

import logging
import re
from itertools import pairwise
from pathlib import Path
from statistics import median

import pdfplumber

from .base import Document, Page, make_doc_id
from .ocr import TesseractOCR, render_pdf_page

logger = logging.getLogger(__name__)

# A page with fewer extractable characters than this is treated as a scan.
MIN_TEXT_CHARS = 40
BULLET_RE = re.compile("^\\s*([-*•●]|\\d+[.)])\\s+")


def is_scanned_page(text: str | None, min_chars: int = MIN_TEXT_CHARS) -> bool:
    """A page is "scanned" when its text layer is (almost) empty."""
    return len((text or "").strip()) < min_chars


def _font_signature(line: dict) -> tuple[float, bool]:
    chars = line.get("chars") or []
    if not chars:
        return 0.0, False
    size = round(float(median(c.get("size", 0.0) for c in chars)), 1)
    bold = sum("bold" in str(c.get("fontname", "")).lower() for c in chars) > len(chars) / 2
    return size, bold


def extract_page_text(page) -> str:
    """Extract text and restore paragraph breaks as blank lines.

    pdfplumber returns one line per visual line with no paragraph markers. A blank line is
    inserted before a line when the vertical gap is clearly larger than the line spacing
    inside a paragraph, when the font size or weight changes (headings), or when the line
    starts a bullet.
    """
    lines = page.extract_text_lines(layout=False, strip=True, return_chars=True)
    if not lines:
        return ""
    gaps = [b["top"] - a["bottom"] for a, b in pairwise(lines)]
    # The smallest regular gap is the spacing between lines of the same paragraph.
    # (A median would be dominated by paragraph gaps on pages of one-line paragraphs.)
    positive = [g for g in gaps if g >= 1.0]
    typical_gap = min(positive) if positive else 0.0
    right_edge = max(line["x1"] for line in lines)
    out = [lines[0]["text"]]
    for previous, line, gap in zip(lines, lines[1:], gaps, strict=False):
        # A sentence that ends well before the right margin did not wrap: it ends a paragraph.
        short_final_line = previous["text"].rstrip().endswith((".", "!", "?", ":")) and (
            previous["x1"] < right_edge * 0.85
        )
        new_paragraph = (
            gap > max(2.0, typical_gap * 1.5)
            or short_final_line
            or _font_signature(line) != _font_signature(previous)
            or BULLET_RE.match(line["text"]) is not None
        )
        if new_paragraph:
            out.append("")
        out.append(line["text"])
    return "\n".join(out)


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
        texts = [extract_page_text(page) for page in pdf.pages]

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
