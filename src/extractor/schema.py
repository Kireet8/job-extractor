"""Schema for structured job posting extraction.

This is the single source of truth for what we extract. The Pydantic model
is used three ways:
    1. To validate model outputs at runtime.
    2. To generate the JSON schema we hand the LLM (via .model_json_schema()).
    3. To validate hand-labeled ground truth before scoring.

Design notes:
    * Every field is Optional. Job postings vary wildly; forcing a value
      invites hallucination. "Missing" is a legitimate, scoreable answer.
    * Categorical fields use Literal types so the LLM is constrained.
    * Salary is normalized to annual USD to make numeric scoring tractable.
      The original currency/period is preserved for audit.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

SeniorityLevel = Literal[
    "intern", "junior", "mid", "senior", "staff", "principal", "lead", "manager", "director"
]

EmploymentType = Literal["full_time", "part_time", "contract", "internship", "temporary"]

RemotePolicy = Literal["on_site", "hybrid", "remote", "remote_with_restrictions"]


class SalaryRange(BaseModel):
    """Salary range, normalized to annual USD where possible.

    `min` and `max` are always annualized USD if `currency_original` is known.
    If the posting gives an hourly rate, we annualize at 2080 hours.
    If the currency cannot be confidently identified as USD-equivalent,
    leave the normalized fields None and only fill the originals.
    """

    min: Optional[float] = Field(None, description="Annualized minimum in USD.")
    max: Optional[float] = Field(None, description="Annualized maximum in USD.")
    currency_original: Optional[str] = Field(
        None, description="ISO-4217-ish currency code as stated, e.g. 'USD', 'EUR', 'GBP'."
    )
    period_original: Optional[Literal["hour", "day", "month", "year"]] = Field(
        None, description="The period as stated in the posting before normalization."
    )

    @field_validator("min", "max")
    @classmethod
    def _non_negative(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and v < 0:
            raise ValueError("salary must be non-negative")
        return v


class JobPosting(BaseModel):
    """Structured representation of a job posting."""

    job_title: Optional[str] = Field(None, description="The posted title, verbatim.")
    company: Optional[str] = Field(None, description="Hiring company name.")
    location: Optional[str] = Field(
        None, description="Primary location as stated (city, region, country)."
    )
    remote_policy: Optional[RemotePolicy] = Field(
        None,
        description=(
            "on_site = must be in office; hybrid = mix; remote = fully remote anywhere; "
            "remote_with_restrictions = remote but only in specified geos."
        ),
    )
    employment_type: Optional[EmploymentType] = None
    seniority_level: Optional[SeniorityLevel] = Field(
        None,
        description=(
            "Inferred from title and YOE if not stated. Use 'mid' for unspecified IC roles "
            "with 2-5 YOE. 'staff' and 'principal' only if explicitly named or 8+ YOE."
        ),
    )
    years_experience_min: Optional[int] = Field(
        None, ge=0, le=50, description="Minimum years of experience stated or clearly implied."
    )
    salary: Optional[SalaryRange] = None
    required_skills: list[str] = Field(
        default_factory=list,
        description=(
            "Hard skills the posting marks as required/must-have. Normalize to lowercase. "
            "Prefer canonical tool names ('python', 'aws', 'postgresql') over phrases."
        ),
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        description="Hard skills marked as nice-to-have, preferred, or a plus.",
    )
    visa_sponsorship: Optional[bool] = Field(
        None,
        description=(
            "True if the posting affirmatively offers sponsorship, False if it affirmatively "
            "denies it, None if unstated."
        ),
    )

    model_config = {"extra": "forbid"}
