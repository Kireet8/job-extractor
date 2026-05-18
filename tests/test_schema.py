"""Tests for the schema. These run without any API access."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from extractor.schema import JobPosting, SalaryRange


def test_minimal_posting_validates() -> None:
    p = JobPosting()
    assert p.required_skills == []
    assert p.preferred_skills == []
    assert p.salary is None


def test_full_posting_round_trip() -> None:
    payload = {
        "job_title": "Senior Data Engineer",
        "company": "Acme",
        "location": "Remote",
        "remote_policy": "remote",
        "employment_type": "full_time",
        "seniority_level": "senior",
        "years_experience_min": 5,
        "salary": {
            "min": 150000,
            "max": 200000,
            "currency_original": "USD",
            "period_original": "year",
        },
        "required_skills": ["python", "sql"],
        "preferred_skills": ["airflow"],
        "visa_sponsorship": True,
    }
    p = JobPosting.model_validate(payload)
    assert p.salary is not None
    assert p.salary.min == 150000
    # Round-trip equality.
    assert json.loads(p.model_dump_json()) == payload


def test_invalid_enum_rejected() -> None:
    with pytest.raises(ValidationError):
        JobPosting(seniority_level="overlord")  # type: ignore[arg-type]


def test_negative_salary_rejected() -> None:
    with pytest.raises(ValidationError):
        SalaryRange(min=-1)


def test_extra_field_rejected() -> None:
    # Catches model drift: if the LLM invents fields, validation fails loudly
    # rather than silently dropping them.
    with pytest.raises(ValidationError):
        JobPosting.model_validate({"job_title": "x", "vibes": "good"})


def test_yoe_bounds() -> None:
    JobPosting(years_experience_min=0)
    JobPosting(years_experience_min=50)
    with pytest.raises(ValidationError):
        JobPosting(years_experience_min=-1)
    with pytest.raises(ValidationError):
        JobPosting(years_experience_min=51)
