"""Loaders for images, Word documents and plain text / Markdown."""

from __future__ import annotations

from pathlib import Path

from .base import Document, Page, make_doc_id
from .ocr import TesseractOCR, read_image


def load_image(path: str | Path, ocr: TesseractOCR) -> Document:
    """OCR an image file; every frame of a multi-page TIFF becomes a page."""
    path = Path(path)
    doc = Document(doc_id=make_doc_id(path), path=str(path))
    for number, frame in enumerate(read_image(path), start=1):
        result = ocr.ocr_image(frame)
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


def load_docx(path: str | Path) -> Document:
    """Read paragraphs and tables from a .docx file.

    Word has no fixed pages, so the whole document is page 1. Headings are emitted with a
    Markdown ``#`` prefix so the chunker can recognise them.
    """
    import docx

    path = Path(path)
    word = docx.Document(str(path))
    lines: list[str] = []
    for paragraph in word.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style is not None else ""
        if style.startswith("heading") or style == "title":
            level = "".join(ch for ch in style if ch.isdigit()) or "1"
            lines.append("#" * int(level) + " " + text)
        else:
            lines.append(text)
    for table in word.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                lines.append(" | ".join(cells))
    text = "\n\n".join(lines)
    return Document(doc_id=make_doc_id(path), path=str(path), pages=[Page(1, text, "text")])


def load_text(path: str | Path) -> Document:
    """Read a .txt or .md file. Form-feed characters split pages."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    parts = raw.split("\f")
    pages = [Page(number=i, text=part.strip(), method="text") for i, part in enumerate(parts, 1)]
    return Document(doc_id=make_doc_id(path), path=str(path), pages=pages)
