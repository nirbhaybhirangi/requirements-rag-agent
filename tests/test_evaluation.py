import pytest

from reqrag.evaluation import (
    cer,
    hit_at_k,
    match_requirements,
    normalize_for_cer,
    recall_at_k,
    reciprocal_rank,
    similarity,
)


def test_cer():
    assert cer("hello world", "hello world") == 0.0
    assert cer("hello  \n world", "hello world") == 0.0  # whitespace is normalised
    assert cer("hellp world", "hello world") == pytest.approx(1 / 11)
    assert cer("", "") == 0.0 and cer("x", "") == 1.0
    text = chr(0x201C) + "quote" + chr(0x201D) + " " + chr(0x2014) + " it" + chr(0x2019) + "s"
    assert normalize_for_cer(text) == '"quote" - it\'s'


def test_retrieval_metrics():
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"b", "z"}, 2) == 0.5
    assert hit_at_k(ranked, {"c"}, 2) == 0.0
    assert reciprocal_rank(ranked, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"z"}) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(ranked, set(), 5)


def test_similarity_ignores_boilerplate():
    assert (
        similarity(
            "The system shall allow patients to book appointments online.",
            "Patients book appointments online",
        )
        > 90
    )


def test_match_requirements_is_one_to_one():
    predicted = [
        "The system shall send an SMS reminder 24 hours before each appointment.",
        "The system shall send an SMS reminder 24 hours before the appointment.",
        "The system shall print invoices.",
    ]
    gold = ["The system shall send an SMS reminder 24 hours before each appointment."]
    result = match_requirements(predicted, gold, threshold=70)
    assert [(i, j) for i, j, _ in result.matches] == [(0, 0)]
    assert result.precision == pytest.approx(1 / 3)
    assert result.recall == 1.0
    assert result.f1 == pytest.approx(0.5)
    assert match_requirements([], gold).precision == 0.0
