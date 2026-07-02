"""Tests for Module 5 — embeddings.

The pure-Python cosine helper is always tested. The real SentenceTransformer model
is only loaded if the package is installed AND the user opts in via RUN_MODEL_TESTS,
since it downloads weights — kept out of the default offline run.
"""

import os

import pytest

from aria.embeddings import cosine_similarity


def test_cosine_identical_is_one():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_cosine_orthogonal_is_zero():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_cosine_zero_vector_is_zero():
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_cosine_ranks_related_above_unrelated(fake_embedder):
    # toy embedder, but enough to confirm ordering logic the pipeline relies on
    base = fake_embedder.encode_one("gradient boosting trees")
    near = fake_embedder.encode_one("boosting gradient ensembles trees")
    far = fake_embedder.encode_one("zzzz qqqq")
    assert cosine_similarity(base, near) > cosine_similarity(base, far)


@pytest.mark.skipif(
    not os.environ.get("RUN_MODEL_TESTS"),
    reason="set RUN_MODEL_TESTS=1 to download and test the real embedding model",
)
def test_real_embedder_dimension():
    from aria.embeddings import Embedder
    emb = Embedder()
    vec = emb.encode_one("hello world")
    assert len(vec) == emb.dimension > 0
