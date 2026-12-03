"""Heading- and paragraph-aware chunking with overlap.

Chunks never cross a page boundary, so every chunk (and every requirement derived from it)
can be traced back to a single document page. Each chunk's text is an exact slice of its
page text: ``page.text[char_start:char_end] == chunk.text``.

Algorithm per page:

1. Split the page into blocks on blank lines (OCR output and PDF text both use them).
2. Classify each block as a heading or a paragraph.
3. Greedily pack consecutive blocks into a chunk of at most ``max_chars``. A heading always
   starts a new chunk, so section titles stay attached to their content.
4. A new chunk repeats the last paragraph of the previous chunk when that paragraph is
   shorter than ``overlap_chars`` (context carry-over for retrieval).
5. A single paragraph longer than ``max_chars`` is split on sentence boundaries.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from .ingest.base import Document, Page

BLOCK_RE = re.compile(r"\S(?:.*?\S)?(?=[ \t]*\n[ \t]*\n|\s*\Z)", re.DOTALL)
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
NUMBERED_HEADING_RE = re.compile(r"^(\d+(\.\d+)*\.?|[A-Z]\.)\s+\S")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    text: str
    char_start: int
    char_end: int
    section: str | None = None
    source_method: str = "text"
    ocr_confidence: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(**data)


@dataclass
class _Block:
    start: int
    end: int
    text: str
    is_heading: bool


def is_heading(block: str) -> bool:
    """Heuristic: short single line, Markdown '#', numbered title, or ALL CAPS, no full stop."""
    text = block.strip()
    if "\n" in text or not text or len(text) > 80:
        return False
    if text.startswith("#"):
        return True
    if text.endswith((".", "?", "!", ",", ";")):
        return False
    words = text.split()
    if len(words) > 10:
        return False
    if text.endswith(":"):
        return len(words) <= 6
    if NUMBERED_HEADING_RE.match(text):
        return True
    letters = [c for c in text if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(letters) >= 3:
        return True
    capitalised = sum(1 for w in words if w[:1].isupper() or not w[:1].isalpha())
    return len(words) <= 6 and capitalised == len(words)


def _blocks(text: str) -> list[_Block]:
    return [
        _Block(m.start(), m.end(), m.group(0), is_heading(m.group(0)))
        for m in BLOCK_RE.finditer(text)
    ]


def _split_long(block: _Block, max_chars: int) -> list[_Block]:
    """Split an oversized paragraph into sentence-aligned pieces of at most ``max_chars``."""
    pieces: list[_Block] = []
    sentence_starts = [0] + [m.end() for m in SENTENCE_END_RE.finditer(block.text)]
    piece_start = 0
    last_good_end = 0
    for start in [*sentence_starts[1:], len(block.text)]:
        end = start
        if end - piece_start > max_chars and last_good_end > piece_start:
            pieces.append(_make_piece(block, piece_start, last_good_end))
            piece_start = _skip_space(block.text, last_good_end)
        last_good_end = end
    if piece_start < len(block.text):
        pieces.append(_make_piece(block, piece_start, len(block.text)))
    return [p for p in pieces if p.text]


def _skip_space(text: str, index: int) -> int:
    while index < len(text) and text[index].isspace():
        index += 1
    return index


def _make_piece(block: _Block, start: int, end: int) -> _Block:
    raw = block.text[start:end]
    stripped = raw.rstrip()
    return _Block(block.start + start, block.start + start + len(stripped), stripped, False)


def _flush(
    chunks: list[Chunk],
    document: Document,
    page: Page,
    blocks: list[_Block],
    section: str | None,
    counter: int,
) -> int:
    """Append the chunk made of ``blocks`` (unless it is only headings); return the counter."""
    if not blocks or all(b.is_heading for b in blocks):
        return counter
    counter += 1
    start, end = blocks[0].start, blocks[-1].end
    chunks.append(
        Chunk(
            chunk_id=f"{document.doc_id}-p{page.number}-c{counter}",
            doc_id=document.doc_id,
            page=page.number,
            text=page.text[start:end],
            char_start=start,
            char_end=end,
            section=section,
            source_method=page.method,
            ocr_confidence=page.ocr_confidence,
        )
    )
    return counter


def chunk_document(
    document: Document, max_chars: int = 600, overlap_chars: int = 150
) -> list[Chunk]:
    """Chunk every page of ``document``. Chunk ids are ``<doc_id>-p<page>-c<n>``."""
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    chunks: list[Chunk] = []
    counter = 0
    for page in document.pages:
        if not page.text.strip():
            continue
        blocks: list[_Block] = []
        for block in _blocks(page.text):
            if not block.is_heading and len(block.text) > max_chars:
                blocks.extend(_split_long(block, max_chars))
            else:
                blocks.append(block)

        section: str | None = None
        current: list[_Block] = []
        current_section: str | None = None

        for block in blocks:
            if block.is_heading:
                counter = _flush(chunks, document, page, current, current_section, counter)
                section = block.text.lstrip("#").strip().rstrip(":")
                current = [block]
                current_section = section
                continue
            size = block.end - current[0].start if current else len(block.text)
            if current and size > max_chars:
                counter = _flush(chunks, document, page, current, current_section, counter)
                previous = current[-1]
                carry = (
                    [previous]
                    if not previous.is_heading and len(previous.text) <= overlap_chars
                    else []
                )
                if carry and block.end - carry[0].start > max_chars:
                    carry = []
                current = [*carry, block]
                current_section = section
            else:
                if not current:
                    current_section = section
                current.append(block)
        counter = _flush(chunks, document, page, current, current_section, counter)
    return chunks


def chunk_documents(
    documents: Iterable[Document], max_chars: int = 600, overlap_chars: int = 150
) -> list[Chunk]:
    out: list[Chunk] = []
    for document in documents:
        out.extend(chunk_document(document, max_chars=max_chars, overlap_chars=overlap_chars))
    return out
