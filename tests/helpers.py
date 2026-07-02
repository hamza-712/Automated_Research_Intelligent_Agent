"""Reusable test doubles (imported by tests and by conftest fixtures).

Kept out of conftest.py so test modules can import them directly without the
"importing from conftest" anti-pattern.
"""

from __future__ import annotations

from typing import List, Type, TypeVar

from pydantic import BaseModel

from aria.llm.base import LLMProvider

T = TypeVar("T", bound=BaseModel)


class FakeLLM(LLMProvider):
    """A scripted LLM.

    * `text_reply` is returned by `generate`.
    * `structured_reply` (a dict) is returned by `generate_structured`, validated
      into the requested schema (so schema mismatches still surface in tests).
    * `fail_times` makes the first N calls raise, to exercise retry/fallback.
    """

    name = "fake"

    def __init__(self, text_reply: str = "ok", structured_reply: dict | None = None,
                 fail_times: int = 0, exc: Exception | None = None):
        self.text_reply = text_reply
        self.structured_reply = structured_reply or {}
        self.fail_times = fail_times
        self.exc = exc or RuntimeError("scripted failure")
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc
        return self.text_reply

    def generate_structured(self, prompt: str, schema: Type[T], max_attempts: int = 3) -> T:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc
        return schema.model_validate(self.structured_reply)


class FakeEmbedder:
    """Deterministic toy embeddings: normalized bag-of-chars over a-z.

    Enough to test relevance/redundancy filtering and similarity ordering without
    downloading a real model.
    """

    _vocab = "abcdefghijklmnopqrstuvwxyz"

    def encode(self, texts, batch_size: int = 32) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def encode_one(self, text: str) -> List[float]:
        return self._vec(text)

    @property
    def dimension(self) -> int:
        return len(self._vocab)

    def _vec(self, text: str) -> List[float]:
        text = text.lower()
        counts = [float(text.count(c)) for c in self._vocab]
        norm = sum(x * x for x in counts) ** 0.5 or 1.0
        return [x / norm for x in counts]
