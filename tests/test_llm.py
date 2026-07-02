"""Tests for Module 1b — the LLM layer.

Covers: JSON fence stripping, the default structured-output parser/retry, quota
detection, and the FallbackLLM provider-switching behaviour. All offline.
"""

from typing import List, Optional

import pytest
from pydantic import BaseModel

from aria.llm.base import LLMProvider, _json_skeleton, strip_code_fence
from aria.llm.errors import QuotaExceededError, looks_like_quota
from aria.llm.fallback import FallbackLLM


class _Schema(BaseModel):
    a: str
    b: int


class _ScriptedText(LLMProvider):
    """Returns a list of replies in order (to exercise retry on bad JSON)."""
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.i = 0

    def generate(self, prompt: str) -> str:
        r = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return r


# --- fence stripping ------------------------------------------------------- #
def test_strip_plain_json():
    assert strip_code_fence('{"x": 1}') == '{"x": 1}'


def test_strip_json_fence():
    assert strip_code_fence('```json\n{"x": 1}\n```') == '{"x": 1}'


def test_strip_bare_fence():
    assert strip_code_fence('```\n{"x": 1}\n```') == '{"x": 1}'


# --- default structured parser -------------------------------------------- #
def test_structured_parses_valid_json():
    p = _ScriptedText(['{"a": "hi", "b": 3}'])
    out = p.generate_structured("prompt", _Schema)
    assert out.a == "hi" and out.b == 3


def test_structured_retries_then_succeeds():
    p = _ScriptedText(["not json", '```json\n{"a":"x","b":1}\n```'])
    out = p.generate_structured("prompt", _Schema, max_attempts=2)
    assert out.b == 1


def test_structured_raises_after_max_attempts():
    p = _ScriptedText(["nope", "still nope"])
    with pytest.raises(RuntimeError):
        p.generate_structured("prompt", _Schema, max_attempts=2)


class _Mixed(BaseModel):
    name: str
    tags: List[str]
    count: int
    note: Optional[str] = None


def test_json_skeleton_shows_value_types():
    # The skeleton must distinguish array vs string vs number so a small local model
    # returns a list where a list is required (the bug seen with Gemma).
    sk = _json_skeleton(_Mixed)
    assert sk["name"] == "string"
    assert sk["tags"] == ["string"]          # a LIST, not a bare string
    assert sk["count"] == 0
    assert sk["note"] == "string"            # Optional shows its inner type


# --- quota detection ------------------------------------------------------- #
@pytest.mark.parametrize("msg", [
    "429 Too Many Requests",
    "RESOURCE_EXHAUSTED: quota",
    "You have exceeded your rate limit",
])
def test_looks_like_quota_true(msg):
    assert looks_like_quota(Exception(msg))


def test_looks_like_quota_false():
    assert not looks_like_quota(Exception("connection reset"))


# --- fallback behaviour ---------------------------------------------------- #
class _AlwaysQuota(LLMProvider):
    name = "primary"

    def generate(self, prompt: str) -> str:
        raise QuotaExceededError("quota gone")


class _AlwaysOK(LLMProvider):
    name = "secondary"

    def __init__(self):
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return "local answer"


def test_fallback_switches_on_quota():
    primary, secondary = _AlwaysQuota(), _AlwaysOK()
    llm = FallbackLLM([primary, secondary])
    assert llm.generate("hi") == "local answer"
    # primary should be demoted, so a second call goes straight to secondary
    assert llm.generate("hi") == "local answer"
    assert secondary.calls == 2
    assert "primary" in llm._exhausted


def test_fallback_all_fail_raises():
    llm = FallbackLLM([_AlwaysQuota(), _AlwaysQuota()])
    with pytest.raises(RuntimeError):
        llm.generate("hi")


def test_fallback_requires_provider():
    with pytest.raises(ValueError):
        FallbackLLM([])
