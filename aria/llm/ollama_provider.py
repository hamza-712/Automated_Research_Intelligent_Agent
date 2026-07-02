"""Ollama provider (local fallback — your Gemma model on the D drive).

Talks to a locally running Ollama server over HTTP. No SDK needed — just `requests`
— which keeps the dependency surface tiny. Used automatically when Gemini runs out
of quota, but also usable standalone for fully offline, zero-cost runs.

Prerequisite on your machine (already done): Ollama installed with OLLAMA_MODELS
pointed at D drive, and the model pulled, e.g.  `ollama pull gemma`.
"""

from __future__ import annotations

import logging
from typing import Optional

import requests

from ..config import settings
from .base import LLMProvider
from .errors import ProviderUnavailableError

logger = logging.getLogger("aria.llm.ollama")


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, model: Optional[str] = None, host: Optional[str] = None,
                 timeout: int = 300):
        self.model = model or settings.ollama_model
        self.host = (host or settings.ollama_host).rstrip("/")
        self.timeout = timeout  # local generation can be slow on a P2000; be patient

    def is_available(self) -> bool:
        """True if the Ollama server responds. Cheap GET on the tags endpoint."""
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,            # one JSON response, not a token stream
            "options": {"temperature": 0.2},
        }
        try:
            r = requests.post(f"{self.host}/api/generate", json=payload, timeout=self.timeout)
            r.raise_for_status()
        except requests.RequestException as e:
            raise ProviderUnavailableError(
                f"Ollama request failed at {self.host} (is `ollama serve` running?): {e}"
            ) from e

        data = r.json()
        return (data.get("response") or "").strip()
