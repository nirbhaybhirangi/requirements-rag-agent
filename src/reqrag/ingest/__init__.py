"""Document ingestion: PDF (digital or scanned), images, Word, text and Markdown."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from .base import Document, Page, make_doc_id
from .loaders import load_docx, load_image, load_text
from .ocr import PreprocessConfig, TesseractOCR, find_tesseract
from .pdf import load_pdf

logger = logging.getLogger(__name__)

PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DOCX_SUFFIXES = {".docx"}
TEXT_SUFFIXES = {".txt", ".md", ".markdown"}
SUPPORTED_SUFFIXES = PDF_SUFFIXES | IMAGE_SUFFIXES | DOCX_SUFFIXES | TEXT_SUFFIXES

__all__ = [
    "SUPPORTED_SUFFIXES",
    "Document",
    "Page",
    "PreprocessConfig",
    "TesseractOCR",
    "expand_paths",
    "find_tesseract",
    "load_document",
    "load_documents",
    "make_doc_id",
]


def expand_paths(paths: Iterable[str | Path]) -> list[Path]:
    """Expand directories into the supported files they contain (sorted, non-recursive)."""
    files: list[Path] = []
    for item in paths:
        path = Path(item)
        if path.is_dir():
            files.extend(
                sorted(p for p in path.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)
            )
        elif path.exists():
            files.append(path)
        else:
            raise FileNotFoundError(f"Input not found: {path}")
    return files


def load_document(
    path: str | Path, ocr: TesseractOCR | None = None, dpi: int = 300, force_ocr: bool = False
) -> Document:
    """Load one file, choosing the loader from its extension."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        return load_pdf(path, ocr=ocr, dpi=dpi, force_ocr=force_ocr)
    if suffix in IMAGE_SUFFIXES:
        if ocr is None:
            raise RuntimeError(f"{path.name} is an image and needs OCR, but OCR is disabled")
        return load_image(path, ocr)
    if suffix in DOCX_SUFFIXES:
        return load_docx(path)
    if suffix in TEXT_SUFFIXES:
        return load_text(path)
    raise ValueError(
        f"Unsupported file type {suffix!r} for {path.name}; "
        f"supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
    )


def load_documents(
    paths: Iterable[str | Path], ocr: TesseractOCR | None = None, dpi: int = 300
) -> list[Document]:
    """Load several files (directories are expanded) and make document ids unique."""
    documents: list[Document] = []
    seen: dict[str, int] = {}
    for path in expand_paths(paths):
        doc = load_document(path, ocr=ocr, dpi=dpi)
        count = seen.get(doc.doc_id, 0)
        seen[doc.doc_id] = count + 1
        if count:
            doc.doc_id = f"{doc.doc_id}_{count + 1}"
        logger.info(
            "Loaded %s: %d page(s), OCR pages %s", doc.doc_id, len(doc.pages), doc.ocr_pages
        )
        documents.append(doc)
    return documents
