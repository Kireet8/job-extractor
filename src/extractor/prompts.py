"""Prompts for the extraction strategies.

We keep prompts in one module so we can:
    * Diff them in version control.
    * Reference them by name from the strategies.
    * Audit exactly what the model was told when reviewing failures.

The schema description is included verbatim from `schema.py` so the prompt
and the validator can never drift apart.
"""

from __future__ import annotations

import json

from .schema import JobPosting

# Pretty-printed JSON schema. We hand the LLM a JSON schema string rather than
# the raw class because (a) it's portable and (b) it forces the model to think
# in JSON-shaped output. Filtering out $defs noise that doesn't help the model.
_JSON_SCHEMA = json.dumps(JobPosting.model_json_schema(), indent=2)


SYSTEM_BASE = """You extract structured information from job postings.

Hard rules (violating these breaks evaluation):
1. Output ONLY valid JSON conforming to the provided schema. No prose, no markdown fences.
2. If a field is not stated AND cannot be confidently inferred, use null (or [] for list fields).
3. Never invent specifics. A vague "competitive salary" is null, not a guess.
4. Distinguish "required" vs "preferred" skills carefully. If the posting says
   "must have X", X is required. If it says "experience with Y is a plus" or
   "nice to have", Y is preferred. When phrasing is ambiguous, default to required
   only if the posting lists it under a "Requirements"/"Qualifications" header
   without a "preferred" qualifier.
5. Normalize skills to lowercase canonical tool names ("python", "aws", "postgresql"),
   not phrases ("strong python skills").
6. For salary: if currency is USD, annualize hourly rates at 2080 hours/year.
   If the currency is not USD, leave min/max null and record currency_original.
7. visa_sponsorship is True only if the posting explicitly offers it,
   False only if it explicitly denies it, null otherwise.
"""


def _schema_block() -> str:
    return f"The output MUST conform to this JSON schema:\n```json\n{_JSON_SCHEMA}\n```"


# ---- Strategy 1: single-shot ------------------------------------------------

SYSTEM_SINGLE_SHOT = SYSTEM_BASE + "\n" + _schema_block()


def user_single_shot(posting_text: str) -> str:
    return (
        "Extract the structured data from the job posting below. "
        "Return only the JSON object.\n\n"
        f"<posting>\n{posting_text}\n</posting>"
    )


# ---- Strategy 2: structured reasoning ---------------------------------------
# Same schema, but we ask the model to think field-by-field inside a <scratchpad>
# tag before producing the final JSON. The eval will strip the scratchpad.
# Hypothesis: explicit reasoning helps on the genuinely ambiguous fields
# (seniority_level, required vs preferred, visa_sponsorship). We will check
# whether the gain justifies the extra tokens.

SYSTEM_REASONED = (
    SYSTEM_BASE
    + "\n"
    + "Before producing JSON, reason briefly inside a <scratchpad> tag about:\n"
    + "  - the seniority level (and the YOE evidence)\n"
    + "  - which skills are required vs preferred (and the exact phrasing that decided it)\n"
    + "  - the salary (currency, period, any normalization)\n"
    + "  - visa sponsorship (quote the relevant line, or note 'not stated')\n"
    + "After the </scratchpad> tag, output the JSON object and nothing else.\n"
    + "\n"
    + _schema_block()
)


def user_reasoned(posting_text: str) -> str:
    return (
        "Extract the structured data from the job posting below. "
        "Reason in <scratchpad> first, then output JSON.\n\n"
        f"<posting>\n{posting_text}\n</posting>"
    )
