"""Strategy interface.

Every extraction strategy is just: posting_text -> (JobPosting, telemetry).
Keeping the contract this thin lets us add new strategies (few-shot, two-pass,
field-by-field decomposition) without touching the eval harness.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError

from ..client import LLMClient, LLMResponse
from ..schema import JobPosting


@dataclass
class ExtractionResult:
    """What every strategy returns."""

    posting: JobPosting | None  # None if we couldn't parse valid JSON
    raw_response: str
    parse_error: str | None  # populated if posting is None
    input_tokens: int
    output_tokens: int
    model: str
    strategy_name: str


class Strategy(Protocol):
    name: str

    def extract(self, posting_text: str, client: LLMClient) -> ExtractionResult: ...


# ---- shared parsing helpers -------------------------------------------------

# Matches the first balanced-looking JSON object. We don't need a full parser;
# the model is instructed to emit a single object, and we only fall back to
# regex search when there's preamble we couldn't suppress (e.g. markdown fence).
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_to_posting(text: str) -> tuple[JobPosting | None, str | None]:
    """Best-effort: extract a JSON object from `text` and validate it.

    Returns (posting, None) on success or (None, error_message) on failure.
    """
    candidate = text.strip()
    # Strip common markdown fence styles even though the prompt forbids them.
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    # If there's still prose around it, grab the first JSON object.
    if not candidate.startswith("{"):
        m = _JSON_OBJ_RE.search(candidate)
        if not m:
            return None, "no JSON object found in response"
        candidate = m.group(0)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as e:
        return None, f"json decode error: {e}"
    try:
        return JobPosting.model_validate(data), None
    except ValidationError as e:
        return None, f"schema validation error: {e}"


def strip_scratchpad(text: str) -> str:
    """Remove a <scratchpad>...</scratchpad> block if present."""
    return re.sub(r"<scratchpad>.*?</scratchpad>", "", text, flags=re.DOTALL).strip()


def make_result(
    *,
    name: str,
    posting: JobPosting | None,
    err: str | None,
    raw: str,
    resp: LLMResponse,
) -> ExtractionResult:
    return ExtractionResult(
        posting=posting,
        raw_response=raw,
        parse_error=err,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        model=resp.model,
        strategy_name=name,
    )
