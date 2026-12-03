import pytest
from pydantic import ValidationError

from reqrag.quality import find_duplicates, lint_requirements, lint_statement
from reqrag.schema import (
    DraftRequirementSet,
    Priority,
    Requirement,
    RequirementSet,
    RequirementType,
    RunMetadata,
    SourceRef,
)


def req(rid: str, statement: str, rtype: str = "functional", **kw) -> Requirement:
    return Requirement(id=rid, type=rtype, statement=statement, **kw)


def codes(statement: str, rtype=None) -> list[str]:
    return [w.code for w in lint_statement(statement, rtype)]


def test_requirement_validation():
    r = req(
        "FR-001",
        "The system shall   allow patients to book appointments.",
        source_refs=[SourceRef(doc="brief", page=1, chunk_id="brief-p1-c1", quote="Patients...")],
        priority="Must",
    )
    assert r.statement == "The system shall allow patients to book appointments."
    assert r.priority == Priority.must
    with pytest.raises(ValidationError, match="FR-001 or NFR-001"):
        req("REQ-1", "The system shall export reports.")
    with pytest.raises(ValidationError, match="does not match type"):
        req("NFR-001", "The system shall export reports.")
    with pytest.raises(ValidationError, match="shall"):
        req("FR-002", "The system should export reports.")
    with pytest.raises(ValidationError):
        req("FR-003", "The system shall export.", confidence=1.5)


def test_requirement_set_helpers():
    reqs = [
        req("FR-001", "The system shall export reports to CSV."),
        req("NFR-001", "The system shall respond within 2 seconds.", "non_functional"),
    ]
    rs = RequirementSet(requirements=reqs, metadata=RunMetadata(provider="heuristic"))
    assert [r.id for r in rs.functional] == ["FR-001"]
    assert [r.id for r in rs.non_functional] == ["NFR-001"]
    assert rs.get("NFR-001") is reqs[1]
    assert RequirementSet.model_validate_json(rs.model_dump_json()).requirements == reqs


def test_draft_schema_is_json_schema_with_enums():
    schema = DraftRequirementSet.model_json_schema()
    draft = schema["$defs"]["DraftRequirement"]
    assert draft["properties"]["priority"]["enum"] == ["Must", "Should", "Could", "Won't"]
    assert set(draft["required"]) >= {"type", "statement", "source_refs"}


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("The system shall be fast and user-friendly.", "AMBIGUOUS_TERM"),
        ("The system shall send reminders if possible.", "ESCAPE_CLAUSE"),
        ("The system shall export PDF, CSV, etc.", "OPEN_ENDED"),
        ("The system shall notify the patient and/or the doctor.", "OPEN_ENDED"),
        ("The portal should send reminders.", "MISSING_SHALL"),
        ("The system shall log in users and shall send reminders.", "COMPOUND"),
        ("The system shall be handled by the IT team.", "PASSIVE_VAGUE"),
        ("The system shall retain records for TBD years.", "TBD"),
    ],
)
def test_lint_codes(statement, expected):
    assert expected in codes(statement)


def test_ambiguous_term_reported_once_and_escape_not_double_counted():
    warnings = lint_statement("The system shall be fast, fast and reliable as appropriate.")
    terms = [w.term.lower() for w in warnings if w.code == "AMBIGUOUS_TERM"]
    assert terms == ["fast", "reliable"]
    assert any(w.code == "ESCAPE_CLAUSE" for w in warnings)


def test_missing_shall_names_the_weak_modal():
    (warning,) = [w for w in lint_statement("Users should export reports.") if w.code]
    assert warning.code == "MISSING_SHALL"
    assert "should" in warning.message


def test_unverifiable_only_for_non_functional():
    vague = "The system shall protect patient data."
    assert "UNVERIFIABLE" in codes(vague, "non_functional")
    assert "UNVERIFIABLE" not in codes(vague, "functional")
    assert "UNVERIFIABLE" not in codes(
        "The system shall encrypt data with AES-256.", "non_functional"
    )
    assert "UNVERIFIABLE" not in codes("The system shall comply with GDPR.", "non_functional")


def test_clean_requirement_has_no_warnings():
    statement = "The system shall respond to search requests within 2 seconds for 95% of requests."
    assert codes(statement, RequirementType.non_functional) == []


def test_duplicates_detected_by_similarity():
    statements = [
        "The system shall allow patients to book appointments online.",
        "The system shall export monthly reports.",
        "The system shall allow patients to book an appointment online.",
    ]
    (pair,) = find_duplicates(statements, threshold=0.8)
    assert pair[:2] == (2, 0)
    assert pair[2] >= 0.8


def test_lint_requirements_attaches_warnings():
    reqs = [
        req("FR-001", "The system shall allow patients to book appointments online."),
        req("FR-002", "The system shall allow patients to book appointments online quickly."),
    ]
    lint_requirements(reqs, duplicate_threshold=0.8)
    assert reqs[0].quality_warnings == []
    assert {w.code for w in reqs[1].quality_warnings} == {"AMBIGUOUS_TERM", "DUPLICATE"}
