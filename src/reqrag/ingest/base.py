"""Plain data containers shared by every loader."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Page:
    """One page of extracted text.

    ``method`` records how the text was obtained ("text" for a digital text layer,
    "ocr" for Tesseract). ``ocr_confidence`` is Tesseract's mean word confidence (0-100).
    """

    number: int
    text: str
    method: str = "text"
    ocr_confidence: float | None = None
    skew_angle: float | None = None


@dataclass
class Document:
    doc_id: str
    path: str
    pages: list[Page] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages)

    @property
    def ocr_pages(self) -> list[int]:
        return [page.number for page in self.pages if page.method == "ocr"]


def make_doc_id(path: str | Path) -> str:
    """Derive a stable, readable document id from a file name."""
    stem = Path(path).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return slug or "document"
