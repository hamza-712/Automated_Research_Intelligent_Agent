"""Tests for Module 6 — ChromaDB vector store.

Skipped automatically if chromadb isn't installed yet. Uses the toy FakeEmbedder
so no model download is needed; ChromaDB itself runs fully local/in-temp.
"""

import pytest

chromadb = pytest.importorskip("chromadb")

from aria.vector_store import VectorStore  # noqa: E402


def _store(tmp_path, fake_embedder):
    return VectorStore(path=tmp_path / "chroma", embedder=fake_embedder,
                       collection_name="test")


def test_add_and_count(tmp_path, fake_embedder, sample_papers):
    vs = _store(tmp_path, fake_embedder)
    added = vs.add_papers(sample_papers)
    assert added == len(sample_papers)
    assert vs.count() == len(sample_papers)


def test_add_is_idempotent(tmp_path, fake_embedder, sample_papers):
    vs = _store(tmp_path, fake_embedder)
    vs.add_papers(sample_papers)
    vs.add_papers(sample_papers)              # upsert, not duplicate
    assert vs.count() == len(sample_papers)


def test_search_returns_results(tmp_path, fake_embedder, sample_papers):
    vs = _store(tmp_path, fake_embedder)
    vs.add_papers(sample_papers)
    hits = vs.search("gradient boosting trees", k=2)
    assert len(hits) == 2
    uid, sim, meta = hits[0]
    assert isinstance(sim, float)
    assert "title" in meta


def test_similar_to_uid_excludes_self(tmp_path, fake_embedder, sample_papers):
    vs = _store(tmp_path, fake_embedder)
    vs.add_papers(sample_papers)
    seed = sample_papers[0].uid
    hits = vs.similar_to_uid(seed, k=2)
    assert all(uid != seed for uid, _, _ in hits)
