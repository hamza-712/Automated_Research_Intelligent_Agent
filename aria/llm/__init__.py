"""Module 1b — LLM layer.

`get_llm()` is the single entry point the rest of ARIA uses. It builds a fallback
chain: Gemini first (if a key is configured), then local Gemma via Ollama. Either
provider can be missing and the chain still works with whatever is available.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from ..config import settings
from .base import LLMProvider
from .errors import (
    LLMError,
    ProviderUnavailableError,
    QuotaExceededError,
)
from .fallback import FallbackLLM

logger = logging.getLogger("aria.llm")

__all__ = [
    "LLMProvider",
    "FallbackLLM",
    "LLMError",
    "QuotaExceededError",
    "ProviderUnavailableError",
    "get_llm",
]

_cached: Optional[LLMProvider] = None


def get_llm(prefer_local: bool = False, use_cache: bool = True) -> LLMProvider:
    """Return the shared LLM (a fallback chain).

    Args:
        prefer_local: put Ollama/Gemma first (useful for offline or zero-cost runs).
        use_cache:    reuse one instance per process so the "Gemini exhausted" state
                      is remembered across calls.
    """
    global _cached
    if use_cache and _cached is not None:
        return _cached

    providers: List[LLMProvider] = []

    # Build each provider defensively — a missing dependency or key just means that
    # provider is skipped, not that the whole app breaks.
    gemini = _try_build_gemini()
    ollama = _try_build_ollama()

    if prefer_local:
        providers = [p for p in (ollama, gemini) if p]
    else:
        providers = [p for p in (gemini, ollama) if p]

    if not providers:
        raise RuntimeError(
            "No LLM provider available. Set GEMINI_API_KEY in .env, or run Ollama "
            "locally with a model pulled (e.g. `ollama pull gemma`)."
        )

    llm = FallbackLLM(providers)
    logger.info("LLM chain: %s", " -> ".join(p.name for p in providers))
    if use_cache:
        _cached = llm
    return llm


def _try_build_gemini() -> Optional[LLMProvider]:
    if not settings.has_gemini:
        logger.info("Gemini skipped: no API key configured.")
        return None
    try:
        from .gemini_provider import GeminiProvider
        return GeminiProvider()
    except ProviderUnavailableError as e:
        logger.info("Gemini unavailable: %s", e)
        return None


def _try_build_ollama() -> Optional[LLMProvider]:
    from .ollama_provider import OllamaProvider
    provider = OllamaProvider()
    if not provider.is_available():
        logger.info("Ollama skipped: server not reachable at %s.", settings.ollama_host)
        return None
    return provider


def reset_cache() -> None:
    """Drop the cached LLM (used by tests)."""
    global _cached
    _cached = None
