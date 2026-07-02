"""Module 6 — Vector store (ChromaDB).

Persistent, local vector database on the D drive. Stores one embedding per paper
(keyed by `Paper.uid`) plus light metadata, and answers similarity queries. This
is the substrate the chain builder (Module 9) walks to find related work.

Design choices:
  * ChromaDB in *persistent* mode on D drive — no server, no cloud, survives restarts.
  * We pass our own embeddings (from Module 5) rather than letting Chroma embed,
    so the same model is used everywhere and the GPU is used once per paper.
  * uid is the Chroma id, so re-adding a paper is idempotent (upsert).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .config import settings
from .embeddings import Embedder
from .models import Paper

logger = logging.getLogger("aria.vectorstore")


class VectorStore:
    def __init__(self, path: Optional[Path] = None, embedder: Optional[Embedder] = None,
                 collection_name: str = "papers"):
        try:
            import chromadb
        except ImportError as e:
            raise RuntimeError("chromadb is not installed (`pip install chromadb`).") from e

        self.path = path or settings.chroma_path
        self.path.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder()

        self.client = chromadb.PersistentClient(path=str(self.path))
        # cosine space matches our normalized embeddings
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    # ------------------------------------------------------------------ #
    def add_papers(self, papers: Sequence[Paper]) -> int:
        """Embed and upsert papers. Returns the number added/updated."""
        papers = [p for p in papers if p.title]
        if not papers:
            return 0

        ids = [p.uid for p in papers]
        docs = [p.embedding_text() for p in papers]
        metadatas = [
            {
                "title": p.title,
                "source": p.source,
                "year": p.year or 0,
                "url": p.url,
                "citation_count": p.citation_count or 0,
            }
            for p in papers
        ]
        embeddings = self.embedder.encode(docs)

        self.collection.upsert(
            ids=ids, documents=docs, metadatas=metadatas, embeddings=embeddings
        )
        logger.info("vector store: upserted %d papers", len(ids))
        return len(ids)

    # ------------------------------------------------------------------ #
    def search(self, query: str, k: int = 5) -> List[Tuple[str, float, dict]]:
        """Return up to k (uid, similarity, metadata) tuples for a text query."""
        emb = self.embedder.encode_one(query)
        return self._query_by_embedding(emb, k)

    def similar_to_uid(self, uid: str, k: int = 5) -> List[Tuple[str, float, dict]]:
        """Find papers similar to an already-stored paper (used by the chain builder)."""
        got = self.collection.get(ids=[uid], include=["embeddings"])
        # Newer ChromaDB returns embeddings as a numpy array, so avoid truthiness
        # checks (`or []` / `not embs`) which raise on multi-element arrays.
        embs = got.get("embeddings")
        if embs is None or len(embs) == 0:
            return []
        # exclude the paper itself, so ask for k+1 and drop the self-match
        results = self._query_by_embedding(embs[0], k + 1)
        return [r for r in results if r[0] != uid][:k]

    def _query_by_embedding(self, embedding: Sequence[float], k: int):
        res = self.collection.query(
            query_embeddings=[list(embedding)],
            n_results=k,
            include=["distances", "metadatas"],
        )
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        # cosine distance -> similarity
        return [(i, 1.0 - d, m) for i, d, m in zip(ids, dists, metas)]

    def count(self) -> int:
        return self.collection.count()
