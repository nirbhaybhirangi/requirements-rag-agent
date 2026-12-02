import pytest

from reqrag.chunking import chunk_document, chunk_documents, is_heading
from reqrag.ingest.base import Document, Page

PAGE = """# Booking

Patients must be able to book appointments online.

Receptionists need to reschedule appointments when a doctor is unavailable.

SECURITY AND PRIVACY

All patient data must be encrypted at rest.

Staff accounts should use two-factor authentication."""


def make_doc(*pages: str) -> Document:
    return Document("brief", "brief.txt", [Page(i, text) for i, text in enumerate(pages, 1)])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# Scope", True),
        ("2.1 Functional Needs", True),
        ("SECURITY AND PRIVACY", True),
        ("Stakeholder Wishes", True),
        ("Open questions:", True),
        ("Patients must be able to book appointments online.", False),
        ("the portal should be fast", False),
        ("Line one\nLine two", False),
    ],
)
def test_is_heading(text, expected):
    assert is_heading(text) is expected


def test_chunks_are_exact_slices_of_page_text():
    doc = make_doc(PAGE, "Second page paragraph about reports.")
    chunks = chunk_document(doc, max_chars=150, overlap_chars=60)
    for chunk in chunks:
        page_text = doc.pages[chunk.page - 1].text
        assert page_text[chunk.char_start : chunk.char_end] == chunk.text


def test_headings_start_new_chunks_and_set_section():
    chunks = chunk_document(make_doc(PAGE), max_chars=2000)
    assert [c.section for c in chunks] == ["Booking", "SECURITY AND PRIVACY"]
    assert chunks[0].text.startswith("# Booking")
    assert chunks[1].text.startswith("SECURITY AND PRIVACY")


def test_small_max_chars_splits_and_overlaps():
    chunks = chunk_document(make_doc(PAGE), max_chars=135, overlap_chars=100)
    assert len(chunks) >= 3
    booking = [c for c in chunks if c.section == "Booking"]
    assert len(booking) == 2
    # The short first paragraph is carried into the next chunk as overlap.
    assert "book appointments online" in booking[1].text


def test_chunk_ids_unique_and_pages_tracked():
    chunks = chunk_documents([make_doc(PAGE, "Page two needs exports to CSV.")])
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "brief-p1-c1"
    assert chunks[-1].page == 2


def test_long_paragraph_is_split_on_sentences():
    sentence = "The system shall export the weekly report to CSV for the manager. "
    doc = make_doc(sentence * 30)
    chunks = chunk_document(doc, max_chars=300, overlap_chars=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_empty_pages_are_skipped_and_bad_config_rejected():
    assert chunk_document(make_doc("", "   ")) == []
    with pytest.raises(ValueError):
        chunk_document(make_doc(PAGE), max_chars=10)


def test_round_trip_dict():
    chunk = chunk_document(make_doc(PAGE))[0]
    assert type(chunk).from_dict(chunk.to_dict()) == chunk
