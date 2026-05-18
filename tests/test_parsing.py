"""Tests for the JSON-parsing helpers in strategies/base.py.

These cover the messy reality that LLMs sometimes wrap output in markdown fences,
emit preamble, or include scratchpads — the prompt forbids all of this but a
robust parser is cheap insurance.
"""

from __future__ import annotations

from extractor.strategies.base import parse_json_to_posting, strip_scratchpad


def test_parses_bare_json() -> None:
    raw = '{"job_title": "Engineer", "required_skills": ["python"]}'
    posting, err = parse_json_to_posting(raw)
    assert err is None
    assert posting is not None
    assert posting.job_title == "Engineer"


def test_strips_markdown_fence() -> None:
    raw = '```json\n{"job_title": "Engineer"}\n```'
    posting, err = parse_json_to_posting(raw)
    assert err is None
    assert posting is not None
    assert posting.job_title == "Engineer"


def test_extracts_object_from_preamble() -> None:
    raw = 'Here is the result:\n\n{"job_title": "Engineer"}'
    posting, err = parse_json_to_posting(raw)
    assert err is None
    assert posting is not None


def test_reports_decode_error() -> None:
    raw = "{not valid json"
    posting, err = parse_json_to_posting(raw)
    assert posting is None
    assert err is not None


def test_reports_schema_error_on_unknown_field() -> None:
    # extra=forbid in schema means bogus fields surface clearly.
    raw = '{"job_title": "Engineer", "vibes": "good"}'
    posting, err = parse_json_to_posting(raw)
    assert posting is None
    assert err is not None and "validation" in err


def test_strip_scratchpad_removes_block() -> None:
    raw = "<scratchpad>thinking...</scratchpad>{\"job_title\": \"x\"}"
    cleaned = strip_scratchpad(raw)
    assert cleaned.startswith("{")
    assert "scratchpad" not in cleaned


def test_strip_scratchpad_no_op_when_absent() -> None:
    raw = '{"job_title": "x"}'
    assert strip_scratchpad(raw) == raw
