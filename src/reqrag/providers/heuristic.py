"""Offline, rule-based provider (the default). No model, no network, no API key."""

from __future__ import annotations

from collections.abc import Sequence

from ..chunking import Chunk
from ..rules import acceptance_criteria, classify, extract_candidates, moscow, split_sentences
from ..schema import Requirement, RequirementSet, RunMetadata, SourceRef
from .base import assign_ids


class HeuristicProvider:
    name = "heuristic"
    model: str | None = None
    needs_full_context = True

    def generate_requirements(
        self, context_chunks: Sequence[Chunk], instructions: str = ""
    ) -> RequirementSet:
        requirements: list[Requirement] = []
        by_statement: dict[str, Requirement] = {}
        for chunk in context_chunks:
            for sentence in split_sentences(chunk.text):
                for candidate in extract_candidates(sentence):
                    ref = SourceRef(
                        doc=chunk.doc_id,
                        page=chunk.page,
                        chunk_id=chunk.chunk_id,
                        quote=sentence.text[:400],
                    )
                    key = candidate.statement.lower()
                    if key in by_statement:  # overlapping chunks repeat sentences
                        existing = by_statement[key]
                        if all(r.chunk_id != ref.chunk_id for r in existing.source_refs):
                            existing.source_refs.append(ref)
                        continue
                    rtype, category = classify(candidate.quote)
                    confidence = candidate.confidence
                    if chunk.ocr_confidence is not None:
                        confidence *= 0.5 + 0.5 * min(chunk.ocr_confidence, 100.0) / 100.0
                    where = f"'{chunk.section}'" if chunk.section else "the document"
                    who = (
                        f" by the {sentence.speaker_role.lower()}" if sentence.speaker_role else ""
                    )
                    prefix = "FR" if rtype.value == "functional" else "NFR"
                    requirement = Requirement(
                        id=f"{prefix}-{len(requirements) + 1:03d}",
                        type=rtype,
                        category=category,
                        statement=candidate.statement,
                        rationale=f"Stated{who} in {where} ({chunk.doc_id}, page {chunk.page}).",
                        priority=moscow(candidate.quote),
                        acceptance_criteria=acceptance_criteria(candidate, rtype),
                        source_refs=[ref],
                        confidence=round(confidence, 2),
                    )
                    by_statement[key] = requirement
                    requirements.append(requirement)
        return RequirementSet(
            requirements=assign_ids(requirements),
            metadata=RunMetadata(provider=self.name, notes=["rule-based extraction"]),
        )
