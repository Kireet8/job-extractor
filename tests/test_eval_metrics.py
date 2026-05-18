"""Tests for the eval scoring functions. No API access required."""

from __future__ import annotations

from extractor.eval import (
    _equal_salary_value,
    _equal_str,
    _set_prf,
    score_example,
)
from extractor.schema import JobPosting, SalaryRange


def test_equal_str_normalizes_case_and_punct() -> None:
    assert _equal_str("Senior Data Engineer", "senior data engineer")
    assert _equal_str("Acme, Inc.", "acme inc")
    assert not _equal_str("Acme", "Beta")
    assert _equal_str(None, None)
    assert not _equal_str(None, "x")


def test_equal_salary_tolerance() -> None:
    assert _equal_salary_value(150_000, 150_000)
    assert _equal_salary_value(149_000, 150_000)  # within 5%
    assert not _equal_salary_value(140_000, 150_000)  # outside 5%
    assert _equal_salary_value(None, None)
    assert not _equal_salary_value(150_000, None)


def test_set_prf_both_empty_is_perfect() -> None:
    p, r, f1 = _set_prf([], [])
    assert (p, r, f1) == (1.0, 1.0, 1.0)


def test_set_prf_partial_overlap() -> None:
    p, r, f1 = _set_prf(["python", "sql", "java"], ["python", "sql", "go"])
    # 2 of 3 predicted are correct -> P = 2/3
    # 2 of 3 gold are recalled    -> R = 2/3
    assert abs(p - 2 / 3) < 1e-9
    assert abs(r - 2 / 3) < 1e-9
    assert abs(f1 - 2 / 3) < 1e-9


def test_set_prf_pred_empty_when_gold_not() -> None:
    p, r, f1 = _set_prf([], ["python"])
    assert p == 0.0
    assert r == 0.0
    assert f1 == 0.0


def test_score_example_perfect() -> None:
    gold = JobPosting(
        job_title="Data Engineer",
        company="Acme",
        seniority_level="senior",
        required_skills=["python"],
        salary=SalaryRange(min=100000, max=150000, currency_original="USD", period_original="year"),
    )
    pred = gold.model_copy(deep=True)
    scores = score_example(pred, gold)
    # Every score should be correct=True or f1=1.0
    for s in scores:
        if s.correct is not None:
            assert s.correct, f"{s.field} should be correct"
        if s.f1 is not None:
            assert s.f1 == 1.0, f"{s.field} F1 should be 1.0"


def test_score_example_parse_failure_is_all_wrong() -> None:
    gold = JobPosting(job_title="x", required_skills=["python"])
    scores = score_example(None, gold)
    for s in scores:
        if s.correct is not None:
            assert s.correct is False
        if s.f1 is not None:
            assert s.f1 == 0.0


def test_score_example_partial_credit() -> None:
    gold = JobPosting(
        job_title="Data Engineer",
        seniority_level="senior",
        required_skills=["python", "sql"],
        preferred_skills=["airflow"],
        years_experience_min=5,
    )
    pred = JobPosting(
        job_title="Data Engineer",  # right
        seniority_level="mid",  # wrong
        required_skills=["python"],  # partial
        preferred_skills=["airflow"],  # right
        years_experience_min=5,  # right
    )
    by_field = {s.field: s for s in score_example(pred, gold)}
    assert by_field["job_title"].correct is True
    assert by_field["seniority_level"].correct is False
    assert by_field["years_experience_min"].correct is True
    # required_skills: predicted {python}, gold {python, sql} -> P=1.0, R=0.5, F1=2/3
    assert by_field["required_skills"].precision == 1.0
    assert by_field["required_skills"].recall == 0.5
    assert abs(by_field["required_skills"].f1 - 2 / 3) < 1e-9
    assert by_field["preferred_skills"].f1 == 1.0
