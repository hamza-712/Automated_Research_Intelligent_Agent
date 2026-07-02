"""Module 5 — Embeddings.

Local sentence-transformer embeddings. These power similarity search and the
research-chain builder. Runs comfortably on the P2000 (the MiniLM model is ~80MB
and uses well under 2GB VRAM), so there is no API cost and no rate limit here.

Design choices:
  * Model is loaded lazily and cached on the instance — loading is the expensive
    part, so we do it once and reuse.
  * `encode` always returns plain Python lists (not numpy) so callers and the
    vector store don't take a hard numpy dependency at their boundary.
  * `cosine_similarity` is implemented in pure Python for the few-vector case used
    in tests and chain scoring; ChromaDB handles the large-scale search.
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Sequence

from .config import settings

logger = logging.getLogger("aria.embeddings")


class Embedder:
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.embedding_model
        self._model = None  # lazy

    def _ensure_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError(
                    "sentence-transformers is not installed "
                    "(`pip install sentence-transformers`)."
                ) from e
            logger.info("Loading embedding model %s ...", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    # ------------------------------------------------------------------ #
    def encode(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        """Embed a list of texts. Returns one float vector per input."""
        model = self._ensure_model()
        vectors = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,  # so dot product == cosine similarity
        )
        return [v.tolist() for v in vectors]

    def encode_one(self, text: str) -> List[float]:
        return self.encode([text])[0]

    @property
    def dimension(self) -> int:
        model = self._ensure_model()
        # sentence-transformers v5 renamed get_sentence_embedding_dimension ->
        # get_embedding_dimension; prefer the new name, keep the old as a fallback.
        getter = getattr(model, "get_embedding_dimension", None) or \
            model.get_sentence_embedding_dimension
        return getter()


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors. Returns 0.0 for a zero vector."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
