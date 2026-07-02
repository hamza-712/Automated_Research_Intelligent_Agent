"""LLM provider interface.

Every provider (Gemini, Ollama/Gemma, or a future one) implements `LLMProvider`.
The rest of ARIA depends only on this interface, never on a concrete provider — so
swapping Gemini for Gemma, or adding a new backend, touches nothing downstream.

Two methods:
  * `generate(prompt)`            -> free text
  * `generate_structured(prompt, schema)` -> a validated Pydantic object

`generate_structured` has a shared default implementation here (prompt for JSON,
strip fences, parse, validate, retry) so each provider only has to implement
`generate`. Providers may override it if their SDK has native structured output.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Type, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

logger = logging.getLogger("aria.llm")

T = TypeVar("T", bound=BaseModel)


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return the model's text response. Raise on failure (see errors.py)."""
        raise NotImplementedError

    def is_available(self) -> bool:
        """Cheap check used by the fallback chain. Default: assume available."""
        return True

    # ------------------------------------------------------------------ #
    def generate_structured(self, prompt: str, schema: Type[T], max_attempts: int = 3) -> T:
        """Generate JSON and validate it into `schema`.

        Never trust raw LLM output — this guarantees a typed object or a clear error.
        A concrete JSON skeleton (with the right value *types*) is shown to the model;
        this matters most for smaller local models, which otherwise return, say, a
        string where a list is required. On a parse failure the validation error is
        fed back so the next attempt is corrective rather than a blind retry.
        """
        skeleton = json.dumps(_json_skeleton(schema))
        json_prompt = (
            f"{prompt}\n\n"
            "Respond with a SINGLE valid JSON object only — no markdown, no commentary. "
            f"Match this exact shape (same keys and value types):\n{skeleton}"
        )

        last_err: Exception | None = None
        for attempt in range(max_attempts):
            raw = self.generate(json_prompt)
            cleaned = strip_code_fence(raw)
            try:
                return schema.model_validate(json.loads(cleaned))
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                logger.warning("[%s] structured parse attempt %d/%d failed: %s",
                               self.name, attempt + 1, max_attempts, e)
                json_prompt = (
                    f"{prompt}\n\nYour previous reply was not valid JSON for the schema "
                    f"(error: {e}). Return ONLY a JSON object in exactly this shape, "
                    f"respecting array-vs-string types:\n{skeleton}"
                )

        raise RuntimeError(f"[{self.name}] could not produce valid {schema.__name__}: {last_err}")


def strip_code_fence(text: str) -> str:
    """Remove ```json ... ``` fences models sometimes add around JSON."""
    t = text.strip()
    if t.startswith("```"):
        # drop the opening fence line (``` or ```json)
        t = t.split("\n", 1)[1] if "\n" in t else ""
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def _json_skeleton(schema: Type[BaseModel]) -> dict:
    """A by-example JSON shape for `schema` so the model sees each field's value type."""
    return {name: _example_for(f.annotation) for name, f in schema.model_fields.items()}


def _example_for(annotation) -> object:
    """Map a field annotation to an example value showing its JSON type."""
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (list, tuple, set, frozenset):
        return [_example_for(args[0]) if args else "string"]
    if origin is dict:
        return {}
    if origin is Union:  # Optional[X] is Union[X, None]
        non_none = [a for a in args if a is not type(None)]
        return _example_for(non_none[0]) if non_none else None
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _json_skeleton(annotation)
    if annotation in (int, float):
        return 0
    if annotation is bool:
        return True
    return "string"
