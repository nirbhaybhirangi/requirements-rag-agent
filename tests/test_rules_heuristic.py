import pytest

from reqrag.chunking import Chunk
from reqrag.providers import HeuristicProvider, get_provider
from reqrag.rules import (
    Sentence,
    classify,
    ensure_shall_style,
    extract_candidates,
    is_actor,
    moscow,
    normalize_clause,
    split_sentences,
)
from reqrag.schema import Category, Priority, RequirementType


@pytest.mark.parametrize(
    ("clause", "role", "expected"),
    [
        ("The portal must send a reminder.", None, "The system shall send a reminder."),
        (
            "The system should not store card numbers.",
            None,
            "The system shall not store card numbers.",
        ),
        (
            "Patients must be able to book an appointment online.",
            None,
            "The system shall allow patients to book an appointment online.",
        ),
        (
            "Doctors want to see their daily schedule.",
            None,
            "The system shall allow doctors to see their daily schedule.",
        ),
        (
            "We need to be able to see all bookings.",
            "Receptionist",
            "The system shall allow receptionists to see all bookings.",
        ),
        ("I would like to block slots.", None, "The system shall allow users to block slots."),
        (
            "The clinic manager would like a monthly report.",
            None,
            "The system shall provide the clinic manager with a monthly report.",
        ),
        (
            "All patient data must be encrypted at rest.",
            None,
            "The system shall ensure that all patient data is encrypted at rest.",
        ),
        (
            "Search results must load within 2 seconds.",
            None,
            "The system shall ensure that search results load within 2 seconds.",
        ),
        (
            "The page must load within 2 seconds.",
            None,
            "The system shall ensure that the page loads within 2 seconds.",
        ),
        ("It would be nice if it looked modern.", None, "The system shall look modern."),
        (
            "Yes, doctors need to print the day list.",
            None,
            "The system shall allow doctors to print the day list.",
        ),
        ("Users must export reports.", None, "The system shall allow users to export reports."),
    ],
)
def test_normalize_clause(clause, role, expected):
    assert normalize_clause(clause, role).statement == expected


def test_ability_template():
    candidate = normalize_clause("There must be the ability to export reports.")
    assert candidate is not None
    assert candidate.statement.startswith("The system shall")


@pytest.mark.parametrize(
    "text",
    [
        "Online payment is out of scope for the first release.",
        "It is not yet decided whether doctors can override booked slots.",
        "Should reminders also go out by email?",
        "The clinic manager explained that the paper register will be retired.",
        "The clinic wants to move booking online.",
        "The IT contractor noted that the clinic has no in-house servers.",
        "I'll send the hosting quote by Friday.",
    ],
)
def test_non_requirements_are_skipped(text):
    assert extract_candidates(Sentence(text)) == []


def test_reported_speech_prefix_is_removed():
    (candidate,) = extract_candidates(
        Sentence(
            "Dr. Rao asked about letters; the team agreed that patients "
            "should be able to upload PDFs."
        )
    )
    assert candidate.statement == "The system shall allow patients to upload PDFs."


def test_labels_and_speakers():
    text = (
        "Open question: should we add email?\n\n"
        "Asha (Receptionist): We need to see all bookings. The screen is broken.\n"
        "Dr. Rao (Doctor): I would like to block out slots."
    )
    sentences = split_sentences(text)
    assert sentences[0].label == "open question"
    assert [s.speaker_role for s in sentences[1:]] == ["Receptionist", "Receptionist", "Doctor"]
    assert sentences[1].text == "We need to see all bookings."


def test_sentence_split_keeps_abbreviations_and_bullets():
    text = "# Needs\n\n- Dr. Rao wants a list.\n- Staff must log in. Patients can pay later."
    sentences = [s.text for s in split_sentences(text)]
    assert sentences == ["Dr. Rao wants a list.", "Staff must log in.", "Patients can pay later."]


def test_is_actor():
    assert is_actor("Receptionists")
    assert is_actor("The clinic manager")
    assert is_actor("we")
    assert not is_actor("Search results for available slots")
    assert not is_actor("The paper register")
    assert not is_actor("The clinic")


@pytest.mark.parametrize(
    ("text", "rtype", "category"),
    [
        ("Pages must load within 2 seconds.", RequirementType.non_functional, Category.performance),
        ("Data must be encrypted at rest.", RequirementType.non_functional, Category.security),
        ("The portal shall be available 99.5% of the time.", "non_functional", "availability"),
        ("Patients can book an available time slot.", RequirementType.functional, Category.other),
        ("Send an SMS reminder.", RequirementType.functional, Category.interface),
        ("Export a monthly report to CSV.", RequirementType.functional, Category.data),
        ("Comply with data protection regulations.", "non_functional", "compliance"),
    ],
)
def test_classify(text, rtype, category):
    assert classify(text) == (RequirementType(rtype), Category(category))


def test_moscow():
    assert moscow("Patients must book") == Priority.must
    assert moscow("Doctors want to see") == Priority.should
    assert moscow("It would be nice if") == Priority.could


def test_ensure_shall_style():
    assert ensure_shall_style("The system shall do X.") == "The system shall do X."
    assert ensure_shall_style("Reports must be exported weekly.") == (
        "The system shall ensure that reports are exported weekly."
    )
    assert ensure_shall_style("Nice dashboards").startswith("The system shall satisfy")


def make_chunk(text: str, cid: str = "brief-p1-c1", **kw) -> Chunk:
    return Chunk(cid, "brief", 1, text, 0, len(text), section="Needs", **kw)


def test_heuristic_provider_end_to_end():
    chunk = make_chunk(
        "# Needs\n\n- Patients must be able to book appointments online.\n"
        "- The portal should be fast.\n- Next meeting: Friday."
    )
    result = HeuristicProvider().generate_requirements([chunk])
    assert [r.id for r in result.requirements] == ["FR-001", "NFR-001"]
    book, fast = result.requirements
    assert book.priority == Priority.must
    assert book.source_refs[0].chunk_id == "brief-p1-c1"
    assert book.acceptance_criteria
    assert fast.category == Category.performance
    assert result.metadata.provider == "heuristic"


def test_heuristic_merges_overlapping_chunks_and_uses_ocr_confidence():
    text = "Staff accounts shall use two-factor authentication."
    a = make_chunk(text, "doc-p1-c1")
    b = make_chunk(text, "doc-p1-c2", source_method="ocr", ocr_confidence=50.0)
    (req,) = HeuristicProvider().generate_requirements([a, b]).requirements
    assert [r.chunk_id for r in req.source_refs] == ["doc-p1-c1", "doc-p1-c2"]
    low = HeuristicProvider().generate_requirements([b]).requirements[0]
    assert low.confidence < req.confidence


def test_get_provider():
    assert get_provider("heuristic").name == "heuristic"
    with pytest.raises(ValueError):
        get_provider("gpt")


def test_acceptance_criteria_skip_clock_times():
    from reqrag.rules import acceptance_criteria

    candidate = normalize_clause("The portal shall be available 99.5% of the time from 07:00.")
    (criterion,) = acceptance_criteria(candidate, RequirementType.non_functional)
    assert criterion.endswith("99.5%.")
