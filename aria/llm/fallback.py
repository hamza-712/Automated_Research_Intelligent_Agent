"""FallbackLLM — try providers in order until one succeeds.

This is the piece that satisfies the requirement: use Gemini while tokens last,
then automatically fall back to the local Gemma model via Ollama.

Behaviour:
  * On a quota error, permanently demote that provider for the rest of the run
    (no point retrying Gemini once it is exhausted) and move to the next.
  * On a generic failure, try the next provider but do NOT permanently demote —
    the issue may be transient.
  * `generate_structured` reuses the same chain so structured calls fail over too.

It implements `LLMProvider` itself, so every intelligence module can depend on a
single object and never know whether the answer came from the cloud or local GPU.
"""

from __future__ import annotations

import logging
from typing import List, Type, TypeVar

from pydantic import BaseModel

from .base import LLMProvider
from .errors import LLMError, QuotaExceededError

logger = logging.getLogger("aria.llm.fallback")

T = TypeVar("T", bound=BaseModel)


class FallbackLLM(LLMProvider):
    name = "fallback"

    def __init__(self, providers: List[LLMProvider]):
        if not providers:
            raise ValueError("FallbackLLM needs at least one provider.")
        self.providers = providers
        self._exhausted: set[str] = set()  # providers demoted after a quota error

    def _active(self) -> List[LLMProvider]:
        return [p for p in self.providers if p.name not in self._exhausted]

    def _run(self, fn_name: str, *args, **kwargs):
        last_err: Exception | None = None
        candidates = self._active() or self.providers  # if all demoted, try anyway

        for provider in candidates:
            try:
                logger.info("[fallback] trying provider: %s", provider.name)
                return getattr(provider, fn_name)(*args, **kwargs)
            except QuotaExceededError as e:
                last_err = e
                logger.warning("[fallback] %s out of quota — demoting and failing over.",
                               provider.name)
                self._exhausted.add(provider.name)
            except (LLMError, Exception) as e:  # noqa: BLE001
                last_err = e
                logger.warning("[fallback] %s failed (%s) — trying next provider.",
                               provider.name, e)

        raise RuntimeError(f"[fallback] all providers failed. Last error: {last_err}")

    def generate(self, prompt: str) -> str:
        return self._run("generate", prompt)

    def generate_structured(self, prompt: str, schema: Type[T], max_attempts: int = 3) -> T:
        return self._run("generate_structured", prompt, schema, max_attempts=max_attempts)
