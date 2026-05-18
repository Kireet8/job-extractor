"""Thin wrapper around the Anthropic client.

Centralizes:
    * Model name (one place to change for a sweep).
    * Retry on transient errors (overloaded, rate limits).
    * Loading API key from environment / .env.

We do NOT abstract over message shape — strategies build their own messages.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from anthropic import Anthropic, APIError, APIStatusError
from dotenv import load_dotenv

# Model IDs as of May 2026. See https://docs.claude.com for the current list.
# Sonnet 4.6 is the default — strong extraction quality at a price that lets us
# iterate on evals. Opus 4.7 is used in strategy comparison for the hard cases.
MODEL_SONNET = "claude-sonnet-4-6"
MODEL_OPUS = "claude-opus-4-7"
MODEL_HAIKU = "claude-haiku-4-5-20251001"

DEFAULT_MODEL = MODEL_SONNET
DEFAULT_MAX_TOKENS = 2048


@dataclass
class LLMResponse:
    """Normalized response with cost-tracking fields."""

    text: str
    input_tokens: int
    output_tokens: int
    model: str
    stop_reason: str | None


class LLMClient:
    def __init__(self, model: str = DEFAULT_MODEL, max_retries: int = 3):
        load_dotenv()
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Put it in your environment or a .env file."
            )
        self._client = Anthropic(api_key=api_key)
        self.model = model
        self.max_retries = max_retries

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Send a single-turn request with simple exponential backoff."""
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                )
                # Concatenate text blocks (there's usually exactly one).
                text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
                return LLMResponse(
                    text=text,
                    input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                    model=resp.model,
                    stop_reason=resp.stop_reason,
                )
            except APIStatusError as e:
                last_err = e
                if e.status_code in (429, 529) and attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                raise
            except APIError as e:
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
                    continue
                raise
        # Should be unreachable, but keeps the type checker happy.
        raise RuntimeError(f"exhausted retries: {last_err}")
