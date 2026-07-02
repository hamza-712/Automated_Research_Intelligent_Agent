"""Module 1a — Configuration.

Loads settings from a `.env` file (see `.env.example`) into a single typed
`Settings` object. Import `settings` anywhere; it is created once at import time.

Design choice: a frozen dataclass (not a dict) so every setting is typed,
discoverable by the IDE, and immutable at runtime. Defaults live here so the app
still runs with an empty .env for the offline pieces (fetchers, storage).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv is optional; env vars may already be set
    pass


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # --- Gemini (primary LLM) ---
    gemini_api_key: str = field(default_factory=lambda: _get("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _get("GEMINI_MODEL", "gemini-2.5-flash"))
    gemini_pro_model: str = field(default_factory=lambda: _get("GEMINI_PRO_MODEL", "gemini-2.5-pro"))
    # Free-tier guardrails: stay under the daily quota and the requests-per-minute
    # cap by switching to local Gemma *before* hitting the limit (see llm/budget.py).
    gemini_daily_budget: int = field(default_factory=lambda: int(_get("GEMINI_DAILY_BUDGET", "12")))
    gemini_rpm: int = field(default_factory=lambda: int(_get("GEMINI_RPM", "5")))

    # --- Ollama / Gemma (local fallback when Gemini quota runs out) ---
    ollama_host: str = field(default_factory=lambda: _get("OLLAMA_HOST", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _get("OLLAMA_MODEL", "gemma"))

    # --- Embeddings (local, runs on the P2000) ---
    embedding_model: str = field(
        default_factory=lambda: _get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )

    # --- Storage ---
    data_dir: Path = field(default_factory=lambda: Path(_get("ARIA_DATA_DIR", "./aria_data")))
    max_results: int = field(default_factory=lambda: int(_get("ARIA_MAX_RESULTS", "5")))

    # --- Misc ---
    semantic_scholar_api_key: str = field(
        default_factory=lambda: _get("SEMANTIC_SCHOLAR_API_KEY")
    )
    # Semantic Scholar allows 1 request/second cumulative; space requests just over
    # that to stay safely under the limit (the orchestrator fans out many queries).
    s2_min_interval: float = field(
        default_factory=lambda: float(_get("S2_MIN_INTERVAL", "1.1"))
    )

    def ensure_dirs(self) -> None:
        """Create the data directory tree if it does not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "aria.sqlite3"

    @property
    def seen_papers_path(self) -> Path:
        return self.data_dir / "seen_papers.json"

    @property
    def chroma_path(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def gemini_usage_path(self) -> Path:
        return self.data_dir / "gemini_usage.json"

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    def require_gemini(self) -> None:
        if not self.gemini_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
            )


settings = Settings()
