"""Module 4a — SQLite metadata store.

Persists every paper ARIA has fetched, plus its summary. SQLite is zero-config,
lives in one file on the D drive, and is plenty for a single-user daily monitor.
Embeddings go in ChromaDB (Module 6), not here — relational metadata and vector
data have different access patterns, so they get different stores.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import date
from pathlib import Path
from typing import List, Optional

from ..config import settings
from ..models import Paper, PaperSummary

logger = logging.getLogger("aria.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    uid             TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    authors         TEXT,           -- JSON list
    abstract        TEXT,
    url             TEXT,
    source          TEXT,
    published       TEXT,           -- ISO date
    arxiv_id        TEXT,
    doi             TEXT,
    paper_id        TEXT,
    citation_count  INTEGER,
    summary_json    TEXT,           -- PaperSummary JSON (Module 8)
    first_seen      TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_papers_source ON papers(source);
CREATE INDEX IF NOT EXISTS idx_papers_published ON papers(published);
"""


class Database:
    def __init__(self, path: Optional[Path] = None):
        self.path = path or settings.db_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------------ #
    def upsert_paper(self, paper: Paper) -> bool:
        """Insert a paper. Returns True if newly inserted, False if it already existed.

        On conflict we refresh the citation_count (it grows over time) but never
        clobber an existing summary.
        """
        existing = self.conn.execute(
            "SELECT 1 FROM papers WHERE uid = ?", (paper.uid,)
        ).fetchone()

        self.conn.execute(
            """
            INSERT INTO papers
                (uid, title, authors, abstract, url, source, published,
                 arxiv_id, doi, paper_id, citation_count)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(uid) DO UPDATE SET
                citation_count = excluded.citation_count
            """,
            (
                paper.uid,
                paper.title,
                json.dumps(paper.authors),
                paper.abstract,
                paper.url,
                paper.source,
                paper.published.isoformat() if paper.published else None,
                paper.arxiv_id,
                paper.doi,
                paper.paper_id,
                paper.citation_count,
            ),
        )
        self.conn.commit()
        return existing is None

    def save_papers(self, papers: List[Paper]) -> int:
        """Save many papers; return how many were newly inserted."""
        return sum(1 for p in papers if self.upsert_paper(p))

    # ------------------------------------------------------------------ #
    def save_summary(self, uid: str, summary: PaperSummary) -> None:
        self.conn.execute(
            "UPDATE papers SET summary_json = ? WHERE uid = ?",
            (summary.model_dump_json(), uid),
        )
        self.conn.commit()

    def get_summary(self, uid: str) -> Optional[PaperSummary]:
        row = self.conn.execute(
            "SELECT summary_json FROM papers WHERE uid = ?", (uid,)
        ).fetchone()
        if row and row["summary_json"]:
            return PaperSummary.model_validate_json(row["summary_json"])
        return None

    # ------------------------------------------------------------------ #
    def get_paper(self, uid: str) -> Optional[Paper]:
        row = self.conn.execute("SELECT * FROM papers WHERE uid = ?", (uid,)).fetchone()
        return _row_to_paper(row) if row else None

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]

    def recent(self, limit: int = 10) -> List[Paper]:
        rows = self.conn.execute(
            "SELECT * FROM papers ORDER BY first_seen DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_row_to_paper(r) for r in rows]

    def close(self) -> None:
        self.conn.close()


def _row_to_paper(row: sqlite3.Row) -> Paper:
    published = None
    if row["published"]:
        try:
            published = date.fromisoformat(row["published"])
        except ValueError:
            published = None

    return Paper(
        title=row["title"],
        authors=json.loads(row["authors"] or "[]"),
        abstract=row["abstract"] or "",
        url=row["url"] or "",
        source=row["source"] or "unknown",
        published=published,
        arxiv_id=row["arxiv_id"],
        doi=row["doi"],
        paper_id=row["paper_id"],
        citation_count=row["citation_count"],
    )
