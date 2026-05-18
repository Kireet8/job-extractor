"""Single-shot strategy: prompt once, parse JSON, validate.

This is the baseline. Every more complex strategy needs to beat this on at
least some metric to justify its cost.
"""

from __future__ import annotations

from ..client import LLMClient
from ..prompts import SYSTEM_SINGLE_SHOT, user_single_shot
from .base import ExtractionResult, make_result, parse_json_to_posting


class SingleShotStrategy:
    name = "single_shot"

    def extract(self, posting_text: str, client: LLMClient) -> ExtractionResult:
        resp = client.complete(system=SYSTEM_SINGLE_SHOT, user=user_single_shot(posting_text))
        posting, err = parse_json_to_posting(resp.text)
        return make_result(name=self.name, posting=posting, err=err, raw=resp.text, resp=resp)
