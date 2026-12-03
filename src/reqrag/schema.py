"""Pydantic v2 models for requirements and the wire format LLM providers fill in."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

ID_RE = re.compile(r"^(FR|NFR)-\d{3,}$")
SHALL_RE = re.compile(r"\bshall\b", re.IGNORECASE)


class RequirementType(StrEnum):
    functional = "functional"
    non_functional = "non_functional"


class Category(StrEnum):
    performance = "performance"
    security = "security"
    usability = "usability"
    reliability = "reliability"
    availability = "availability"
    compliance = "compliance"
    data = "data"
    interface = "interface"
    other = "other"


class Priority(StrEnum):
    must = "Must"
    should = "Should"
    could = "Could"
    wont = "Won't"


PRIORITY_RANK = {Priority.must: 0, Priority.should: 1, Priority.could: 2, Priority.wont: 3}

# Categories that describe a quality of the system rather than a behaviour.
QUALITY_CATEGORIES = frozenset(
    {
        Category.performance,
        Category.security,
        Category.usability,
        Category.reliability,
        Category.availability,
        Category.compliance,
    }
)


class SourceRef(BaseModel):
    doc: str
    page: int = Field(ge=1)
    chunk_id: str
    quote: str


class LintWarning(BaseModel):
    code: str
    message: str
    term: str | None = None


class Requirement(BaseModel):
    id: str
    type: RequirementType
    category: Category = Category.other
    statement: str = Field(min_length=10)
    rationale: str = ""
    priority: Priority = Priority.should
    acceptance_criteria: list[str] = Field(default_factory=list)
    source_refs: list[SourceRef] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    quality_warnings: list[LintWarning] = Field(default_factory=list)

    @field_validator("statement")
    @classmethod
    def _shall_style(cls, value: str) -> str:
        value = " ".join(value.split())
        if not SHALL_RE.search(value):
            raise ValueError("statement must be written in 'The system shall ...' style")
        return value

    @model_validator(mode="after")
    def _id_matches_type(self) -> Requirement:
        if not ID_RE.match(self.id):
            raise ValueError(f"id {self.id!r} must look like FR-001 or NFR-001")
        expected = "FR" if self.type == RequirementType.functional else "NFR"
        if self.id.split("-")[0] != expected:
            raise ValueError(f"id {self.id!r} does not match type {self.type.value}")
        return self


class SourceDocument(BaseModel):
    doc_id: str
    path: str
    pages: int
    ocr_pages: list[int] = Field(default_factory=list)
    mean_ocr_confidence: float | None = None


class RunMetadata(BaseModel):
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    provider: str
    model: str | None = None
    embedder: str | None = None
    retrieval_mode: str | None = None
    sources: list[SourceDocument] = Field(default_factory=list)
    chunk_count: int = 0
    notes: list[str] = Field(default_factory=list)


class RequirementSet(BaseModel):
    requirements: list[Requirement] = Field(default_factory=list)
    metadata: RunMetadata

    @property
    def functional(self) -> list[Requirement]:
        return [r for r in self.requirements if r.type == RequirementType.functional]

    @property
    def non_functional(self) -> list[Requirement]:
        return [r for r in self.requirements if r.type == RequirementType.non_functional]

    def get(self, requirement_id: str) -> Requirement | None:
        return next((r for r in self.requirements if r.id == requirement_id), None)


# --------------------------------------------------------------------------- LLM wire format
# LLMs fill in this simpler shape. Ids, page numbers and confidence are assigned by the
# pipeline (not trusted from the model), and every chunk id the model cites is verified.

CategoryName = Literal[
    "performance",
    "security",
    "usability",
    "reliability",
    "availability",
    "compliance",
    "data",
    "interface",
    "other",
]


class DraftSourceRef(BaseModel):
    chunk_id: str = Field(description="Id of the context chunk that states this requirement")
    quote: str = Field(description="Verbatim sentence from that chunk")


class DraftRequirement(BaseModel):
    type: Literal["functional", "non_functional"]
    category: CategoryName
    statement: str = Field(description="One requirement, phrased 'The system shall ...'")
    rationale: str
    priority: Literal["Must", "Should", "Could", "Won't"]
    acceptance_criteria: list[str]
    source_refs: list[DraftSourceRef]


class DraftRequirementSet(BaseModel):
    requirements: list[DraftRequirement]
