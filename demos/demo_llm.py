"""Demo — Module 1b (LLM layer with Gemini -> Gemma fallback).

Shows the fallback chain in action. With a Gemini key it uses Gemini; if the key
is missing or quota is exhausted it automatically uses your local Gemma via Ollama.

    python demos/demo_llm.py

Tip: to force the local path, run with no GEMINI_API_KEY, or call get_llm(prefer_local=True).
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel

from aria.llm import get_llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


class KeywordExpansion(BaseModel):
    original: str
    expanded_keywords: list[str]


def main() -> None:
    llm = get_llm()
    print("LLM chain:", " -> ".join(p.name for p in llm.providers))

    text = llm.generate("In one sentence, what is gradient boosting?")
    print("\n[plain text]\n", text)

    result = llm.generate_structured(
        "Expand the research topic 'XGBoost' into related arXiv search keywords. "
        "Fill 'original' with the topic and 'expanded_keywords' with a list.",
        KeywordExpansion,
    )
    print("\n[structured]")
    print("  original:", result.original)
    print("  expanded:", result.expanded_keywords)
    assert result.expanded_keywords, "Expected at least one expanded keyword."
    print("\nOK: LLM layer + structured output working.")


if __name__ == "__main__":
    main()
