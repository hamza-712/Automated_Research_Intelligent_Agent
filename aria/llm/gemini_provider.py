"""Gemini provider (primary LLM).

Wraps the Google GenAI SDK with retry/backoff. Translates the SDK's quota errors
into ARIA's `QuotaExceededError` so the fallback chain knows to switch to Gemma.

Design choice: the SDK is imported lazily inside `__init__`, so the rest of ARIA
imports cleanly on a machine that only has Ollama installed, and vice versa.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from ..config import settings
from .base import LLMProvider
from .budget import DailyBudget
from .errors import ProviderUnavailableError, QuotaExceededError, looks_like_quota

logger = logging.getLogger("aria.llm.gemini")


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None,
                 max_retries: int = 3, budget: Optional[DailyBudget] = None):
        try:
            from google import genai  # type: ignore
        except ImportError as e:
            raise ProviderUnavailableError(
                "google-genai is not installed (`pip install google-genai`)."
            ) from e

        key = api_key or settings.gemini_api_key
        if not key:
            raise ProviderUnavailableError("GEMINI_API_KEY is not set.")

        self.client = genai.Client(api_key=key)
        self.model = model or settings.gemini_model
        self.max_retries = max_retries
        # Proactive free-tier guard: stop using Gemini *before* the daily cap, and
        # space calls under the per-minute limit. See llm/budget.py.
        self.budget = budget if budget is not None else DailyBudget()

    def is_available(self) -> bool:
        return bool(settings.gemini_api_key)

    def generate(self, prompt: str) -> str:
        # Proactively fail over to Gemma once today's budget is spent, instead of
        # wasting a call to discover the quota is gone.
        if self.budget.would_exceed():
            raise QuotaExceededError(
                f"[gemini] daily budget reached ({self.budget.used_today()}/"
                f"{self.budget.daily_limit}); deferring to local fallback."
            )

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                self.budget.throttle()  # keep under requests-per-minute
                resp = self.client.models.generate_content(model=self.model, contents=prompt)
                self.budget.record()    # count only successful calls
                return (resp.text or "").strip()
            except Exception as e:  # noqa: BLE001
                last_err = e
                if looks_like_quota(e):
                    # Don't waste retries on a quota error — surface it so we fail over.
                    logger.warning("[gemini] quota/rate limit hit: %s", e)
                    raise QuotaExceededError(str(e)) from e
                wait = 2 ** attempt  # 1s, 2s, 4s
                logger.warning("[gemini] attempt %d/%d failed: %s. Waiting %ds",
                               attempt + 1, self.max_retries, e, wait)
                time.sleep(wait)

        raise RuntimeError(f"[gemini] failed after {self.max_retries} retries: {last_err}")
