"""Reasoned strategy: structured scratchpad reasoning, then JSON.

Hypothesis: explicit per-field reasoning improves accuracy on ambiguous fields
(seniority, required vs preferred, visa) at the cost of extra output tokens.
The eval reports both quality and cost so we can judge the tradeoff.
"""

from __future__ import annotations

from ..client import LLMClient
from ..prompts import SYSTEM_REASONED, user_reasoned
from .base import ExtractionResult, make_result, parse_json_to_posting, strip_scratchpad


class ReasonedStrategy:
    name = "reasoned"

    def extract(self, posting_text: str, client: LLMClient) -> ExtractionResult:
        resp = client.complete(
            system=SYSTEM_REASONED,
            user=user_reasoned(posting_text),
            max_tokens=3072,  # scratchpad eats tokens
        )
        cleaned = strip_scratchpad(resp.text)
        posting, err = parse_json_to_posting(cleaned)
        return make_result(name=self.name, posting=posting, err=err, raw=resp.text, resp=resp)
