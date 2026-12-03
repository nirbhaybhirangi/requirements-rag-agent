"""Metrics used by the evaluation scripts in ``scripts/``.

* :func:`cer` - character error rate = Levenshtein distance / reference length, after
  normalising whitespace, quotes and dashes (so layout differences are not counted).
* :func:`recall_at_k`, :func:`reciprocal_rank` - retrieval metrics for one query.
* :func:`match_requirements` - greedy one-to-one fuzzy matching between predicted and
  gold requirement statements (rapidfuzz ``token_set_ratio`` after removing boilerplate).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

QUOTES = str.maketrans({chr(0x2018): "'", chr(0x2019): "'", chr(0x201C): '"', chr(0x201D): '"'})
DASHES = str.maketrans({chr(0x2013): "-", chr(0x2014): "-", chr(0x2212): "-"})


def normalize_for_cer(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(QUOTES).translate(DASHES)
    return re.sub(r"\s+", " ", text).strip()


def cer(hypothesis: str, reference: str) -> float:
    """Character error rate of ``hypothesis`` against ``reference`` (0 = perfect)."""
    ref = normalize_for_cer(reference)
    hyp = normalize_for_cer(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return Levenshtein.distance(hyp, ref) / len(ref)


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        raise ValueError("a query needs at least one relevant id")
    return len(set(ranked_ids[:k]) & relevant) / len(relevant)


def hit_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(ranked_ids[:k]) & relevant else 0.0


def reciprocal_rank(ranked_ids: Sequence[str], relevant: set[str]) -> float:
    for rank, item in enumerate(ranked_ids, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


BOILERPLATE_RE = re.compile(
    r"^(the (system|portal|application) shall( (allow|enable|let|provide))?|"
    r"the system shall ensure that)\s+",
    re.IGNORECASE,
)


def _core(statement: str) -> str:
    return BOILERPLATE_RE.sub("", " ".join(statement.split())).lower()


def similarity(a: str, b: str) -> float:
    """0-100 similarity of two requirement statements, ignoring 'The system shall ...'."""
    return float(fuzz.token_set_ratio(_core(a), _core(b)))


@dataclass
class MatchResult:
    matches: list[tuple[int, int, float]]  # (predicted index, gold index, score)
    n_predicted: int
    n_gold: int

    @property
    def precision(self) -> float:
        return len(self.matches) / self.n_predicted if self.n_predicted else 0.0

    @property
    def recall(self) -> float:
        return len(self.matches) / self.n_gold if self.n_gold else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def match_requirements(
    predicted: Sequence[str], gold: Sequence[str], threshold: float = 70.0
) -> MatchResult:
    """Greedy one-to-one matching: best-scoring pairs first, each side used at most once."""
    candidates = [
        (similarity(p, g), i, j) for i, p in enumerate(predicted) for j, g in enumerate(gold)
    ]
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_p: set[int] = set()
    used_g: set[int] = set()
    matches = []
    for score, i, j in candidates:
        if score < threshold:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j, score))
    return MatchResult(matches=matches, n_predicted=len(predicted), n_gold=len(gold))
