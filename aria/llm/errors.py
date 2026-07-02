"""LLM error types.

Distinguishing *quota/rate* errors from *other* failures matters: the fallback
chain switches provider on a quota error (Gemini -> Gemma) but should not silently
mask a genuine bug (e.g. a malformed prompt) by switching either. We still fall
back on generic failures, but we log them at a higher level.
"""

from __future__ import annotations


class LLMError(Exception):
    """Base class for all LLM-related errors."""


class QuotaExceededError(LLMError):
    """Raised when a provider reports it is out of quota / rate-limited."""


class ProviderUnavailableError(LLMError):
    """Raised when a provider cannot be reached at all (e.g. Ollama not running)."""


# Substrings that, seen in a provider exception message, indicate a quota/rate issue.
QUOTA_SIGNATURES = (
    "quota",
    "rate limit",
    "rate-limit",
    "resource_exhausted",
    "resourceexhausted",
    "429",
    "exceeded",
    "too many requests",
)


def looks_like_quota(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(sig in msg for sig in QUOTA_SIGNATURES)
