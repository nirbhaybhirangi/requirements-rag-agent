"""Requirement quality linter inspired by ISO/IEC/IEEE 29148.

29148 asks for requirements that are necessary, unambiguous, singular, verifiable and
consistent. The checks below approximate the parts that can be detected from text:

=================  ============================================================
Code               What it flags
=================  ============================================================
AMBIGUOUS_TERM     vague words such as "fast", "user-friendly", "robust"
ESCAPE_CLAUSE      "if possible", "as appropriate" ... that make it optional
OPEN_ENDED         "etc.", "and/or", "including but not limited to"
MISSING_SHALL      no binding "shall" (e.g. "should", "will", "must")
COMPOUND           more than one "shall": split into singular requirements
UNVERIFIABLE       non-functional requirement with no measurable criterion
PASSIVE_VAGUE      "shall be handled/supported/managed ..." hides the behaviour
TBD                unresolved placeholders (TBD, TBC, to be determined)
DUPLICATE          embedding similarity with an earlier requirement
=================  ============================================================
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from .embeddings import Embedder, HashingEmbedder
from .schema import LintWarning, Requirement, RequirementType

AMBIGUOUS_TERMS = [
    "fast",
    "quick",
    "quickly",
    "slow",
    "user-friendly",
    "user friendly",
    "easy",
    "easily",
    "simple",
    "intuitive",
    "efficient",
    "efficiently",
    "appropriately",
    "properly",
    "flexible",
    "robust",
    "minimal",
    "adequate",
    "sufficient",
    "reasonable",
    "seamless",
    "seamlessly",
    "modern",
    "state-of-the-art",
    "high performance",
    "high-performance",
    "scalable",
    "secure",
    "securely",
    "reliable",
    "optimal",
    "nice",
    "good",
    "better",
    "large",
    "small",
    "several",
    "many",
    "normally",
    "typically",
    "approximately",
]

ESCAPE_CLAUSES = [
    "as appropriate",
    "if possible",
    "where possible",
    "if feasible",
    "where feasible",
    "as needed",
    "as required",
    "if necessary",
    "where applicable",
    "as soon as possible",
    "to the extent possible",
]

PASSIVE_VAGUE_RE = re.compile(
    r"\b(?:shall\s+be|is|are)\s+(handled|supported|managed|processed|addressed|considered|"
    r"taken care of|dealt with|done|improved|optimi[sz]ed|maximi[sz]ed|minimi[sz]ed|"
    r"enhanced|possible)\b",
    re.IGNORECASE,
)
TBD_RE = re.compile(r"\b(TBD|TBC|TBA|to be (determined|decided|confirmed))\b", re.IGNORECASE)
WEAK_MODAL_RE = re.compile(r"\b(should|must|will|may|might|could|can|needs? to)\b", re.IGNORECASE)
SHALL_RE = re.compile(r"\bshall\b", re.IGNORECASE)
MEASURABLE_RE = re.compile(
    r"\d|\b(GDPR|HIPAA|WCAG|ISO|IEC|AES|TLS|SSL|OWASP|PCI|SOC|NIST|RFC)\b", re.IGNORECASE
)


def _phrase_re(phrases: Sequence[str]) -> re.Pattern[str]:
    alternatives = sorted((re.escape(p) for p in phrases), key=len, reverse=True)
    return re.compile(r"(?<![\w-])(" + "|".join(alternatives) + r")(?![\w-])", re.IGNORECASE)


AMBIGUOUS_RE = _phrase_re(AMBIGUOUS_TERMS)
ESCAPE_RE = _phrase_re(ESCAPE_CLAUSES)
OPEN_ENDED_RE = re.compile(
    r"\betc\b\.?|\band/or\b|\bincluding but not limited to\b|\band so on\b", re.IGNORECASE
)


def lint_statement(
    statement: str, requirement_type: RequirementType | str | None = None
) -> list[LintWarning]:
    """Lint one requirement statement. ``requirement_type`` enables the verifiability check."""
    warnings: list[LintWarning] = []
    text = " ".join(statement.split())

    for match in ESCAPE_RE.finditer(text):
        warnings.append(
            LintWarning(
                code="ESCAPE_CLAUSE",
                term=match.group(0),
                message=f"Escape clause '{match.group(0)}' makes the requirement optional; "
                "state the condition explicitly or remove it.",
            )
        )
    escape_spans = [m.span() for m in ESCAPE_RE.finditer(text)]
    seen_terms: set[str] = set()
    for match in AMBIGUOUS_RE.finditer(text):
        term = match.group(0).lower()
        if term in seen_terms or any(s <= match.start() < e for s, e in escape_spans):
            continue
        seen_terms.add(term)
        warnings.append(
            LintWarning(
                code="AMBIGUOUS_TERM",
                term=match.group(0),
                message=f"Ambiguous term '{match.group(0)}': replace it with a measurable "
                "criterion (a number, unit or named standard).",
            )
        )
    for match in OPEN_ENDED_RE.finditer(text):
        warnings.append(
            LintWarning(
                code="OPEN_ENDED",
                term=match.group(0),
                message=f"Open-ended wording '{match.group(0)}': list every case explicitly.",
            )
        )

    shall_count = len(SHALL_RE.findall(text))
    if shall_count == 0:
        modal = WEAK_MODAL_RE.search(text)
        hint = f" (found '{modal.group(0)}')" if modal else ""
        warnings.append(
            LintWarning(
                code="MISSING_SHALL",
                term=modal.group(0) if modal else None,
                message=f"No binding 'shall'{hint}: write it as 'The system shall ...'.",
            )
        )
    elif shall_count > 1:
        warnings.append(
            LintWarning(
                code="COMPOUND",
                message=f"Compound requirement ({shall_count} 'shall' clauses): split it into "
                "singular requirements.",
            )
        )

    passive = PASSIVE_VAGUE_RE.search(text)
    if passive:
        warnings.append(
            LintWarning(
                code="PASSIVE_VAGUE",
                term=passive.group(0),
                message=f"Vague passive '{passive.group(0)}' hides the expected behaviour; say "
                "what the system does and how it is measured.",
            )
        )

    tbd = TBD_RE.search(text)
    if tbd:
        warnings.append(
            LintWarning(
                code="TBD",
                term=tbd.group(0),
                message=f"Unresolved placeholder '{tbd.group(0)}'.",
            )
        )

    if (
        requirement_type is not None
        and RequirementType(requirement_type) == RequirementType.non_functional
        and not MEASURABLE_RE.search(text)
    ):
        warnings.append(
            LintWarning(
                code="UNVERIFIABLE",
                message="Non-functional requirement has no measurable criterion (number, unit "
                "or named standard), so it cannot be verified by a test.",
            )
        )
    return warnings


def find_duplicates(
    statements: Sequence[str], embedder: Embedder | None = None, threshold: float = 0.85
) -> list[tuple[int, int, float]]:
    """Return ``(later_index, earlier_index, similarity)`` for near-duplicate statements."""
    if len(statements) < 2:
        return []
    embedder = embedder or HashingEmbedder()
    vectors = embedder.embed(list(statements))
    sims = vectors @ vectors.T
    pairs = []
    for i in range(1, len(statements)):
        j = int(np.argmax(sims[i, :i]))
        if sims[i, j] >= threshold:
            pairs.append((i, j, float(sims[i, j])))
    return pairs


def lint_requirements(
    requirements: list[Requirement],
    embedder: Embedder | None = None,
    duplicate_threshold: float = 0.85,
) -> list[Requirement]:
    """Attach ``quality_warnings`` to every requirement (in place) and return the list."""
    for req in requirements:
        req.quality_warnings = lint_statement(req.statement, req.type)
    duplicates = find_duplicates(
        [r.statement for r in requirements], embedder=embedder, threshold=duplicate_threshold
    )
    for later, earlier, similarity in duplicates:
        requirements[later].quality_warnings.append(
            LintWarning(
                code="DUPLICATE",
                term=requirements[earlier].id,
                message=f"Possible duplicate of {requirements[earlier].id} "
                f"(similarity {similarity:.2f}); merge or differentiate them.",
            )
        )
    return requirements
