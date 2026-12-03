"""Provider protocol plus helpers shared by the LLM providers."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from rapidfuzz import fuzz

from ..chunking import Chunk
from ..rules import ensure_shall_style
from ..schema import (
    DraftRequirementSet,
    Requirement,
    RequirementSet,
    RequirementType,
    SourceRef,
)

logger = logging.getLogger(__name__)


class ProviderError(RuntimeError):
    """Raised when a provider cannot return a valid RequirementSet."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    model: str | None
    # True when the provider should see every chunk (cheap, local); False for paid LLMs,
    # which get retrieved context per requirement theme instead.
    needs_full_context: bool

    def generate_requirements(
        self, context_chunks: Sequence[Chunk], instructions: str = ""
    ) -> RequirementSet: ...


def assign_ids(requirements: list[Requirement]) -> list[Requirement]:
    """Renumber requirements FR-001.. / NFR-001.. in their current order."""
    counters = {RequirementType.functional: 0, RequirementType.non_functional: 0}
    out = []
    for req in requirements:
        counters[req.type] += 1
        prefix = "FR" if req.type == RequirementType.functional else "NFR"
        out.append(req.model_copy(update={"id": f"{prefix}-{counters[req.type]:03d}"}))
    return out


SYSTEM_PROMPT = """\
You are a senior requirements engineer. You read excerpts from project documents (client \
briefs, meeting notes, transcripts, OCR'd scans) and extract the software requirements they \
state or clearly imply, following ISO/IEC/IEEE 29148 conventions.

Rules:
- One requirement per item. Split compound statements so that each item has exactly one "shall".
- Write every statement as "The system shall ..." in active voice.
- Keep the stakeholder's meaning. Do not invent numbers, features or constraints that the \
excerpts do not support. If a stakeholder used a vague word (fast, user-friendly, as \
appropriate), keep it in the statement; a separate linter flags it.
- type: "functional" for behaviour the system performs; "non_functional" for qualities \
(performance, security, usability, reliability, availability, compliance).
- category: one of performance, security, usability, reliability, availability, compliance, \
data, interface, other.
- priority (MoSCoW): "Must" for must/shall/need/required, "Should" for should/want/would \
like, "Could" for nice-to-have/ideally, "Won't" for items explicitly deferred.
- acceptance_criteria: 1-3 short, testable checks derived from the excerpt.
- rationale: one sentence on why the stakeholder needs it, based on the excerpt.
- source_refs: cite the id of every chunk that states the requirement, with a verbatim quote \
copied from that chunk. Only cite chunk ids that appear in the context.
- Ignore meeting logistics, background facts, open questions, undecided items and anything \
marked out of scope.
"""


def build_user_prompt(chunks: Sequence[Chunk], instructions: str = "") -> str:
    parts = ["<context>"]
    for chunk in chunks:
        section = f' section="{chunk.section}"' if chunk.section else ""
        parts.append(
            f'<chunk id="{chunk.chunk_id}" doc="{chunk.doc_id}" page="{chunk.page}"{section}>\n'
            f"{chunk.text}\n</chunk>"
        )
    parts.append("</context>")
    task = instructions.strip() or "Extract every requirement stated in the context."
    parts.append(f"\nTask: {task}\nCite chunk ids from the context in source_refs.")
    return "\n".join(parts)


def drafts_to_requirements(
    drafts: DraftRequirementSet, chunks: Sequence[Chunk]
) -> tuple[list[Requirement], list[str]]:
    """Validate LLM output against the context and convert it to Requirements.

    * chunk ids the model cites must exist in the context, otherwise the ref is dropped
    * doc and page come from the chunk, not from the model
    * confidence = 0.5 + 0.4 * (share of refs whose quote is found in the cited chunk)
    """
    by_id = {c.chunk_id: c for c in chunks}
    notes: list[str] = []
    requirements: list[Requirement] = []
    for index, draft in enumerate(drafts.requirements, start=1):
        refs: list[SourceRef] = []
        grounded = 0
        for ref in draft.source_refs:
            chunk = by_id.get(ref.chunk_id)
            if chunk is None:
                notes.append(f"Dropped unknown chunk id {ref.chunk_id!r} cited by the model")
                continue
            if fuzz.partial_ratio(ref.quote.lower(), chunk.text.lower()) >= 85:
                grounded += 1
            refs.append(
                SourceRef(
                    doc=chunk.doc_id, page=chunk.page, chunk_id=chunk.chunk_id, quote=ref.quote
                )
            )
        if not refs:
            notes.append(f"Dropped requirement without a valid source: {draft.statement[:80]!r}")
            continue
        rtype = RequirementType(draft.type)
        prefix = "FR" if rtype == RequirementType.functional else "NFR"
        requirements.append(
            Requirement(
                id=f"{prefix}-{index:03d}",
                type=rtype,
                category=draft.category,
                statement=ensure_shall_style(draft.statement),
                rationale=draft.rationale,
                priority=draft.priority,
                acceptance_criteria=draft.acceptance_criteria,
                source_refs=refs,
                confidence=round(0.5 + 0.4 * grounded / len(refs), 2),
            )
        )
    return requirements, notes
