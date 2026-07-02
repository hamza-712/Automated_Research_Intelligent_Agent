"""Shared pytest fixtures.

Everything here keeps tests **offline and deterministic**: no real network calls,
no API keys, no GPU. Test doubles live in `tests/helpers.py`.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import List

import pytest

# Make `aria` and `tests` importable when running `pytest` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aria.models import Paper          # noqa: E402
from tests.helpers import FakeEmbedder  # noqa: E402


@pytest.fixture
def sample_papers() -> List[Paper]:
    return [
        Paper(title="XGBoost: A Scalable Tree Boosting System",
              authors=["Chen", "Guestrin"], abstract="Gradient boosting trees.",
              url="http://x/1", source="arxiv", arxiv_id="1603.02754",
              published=date(2016, 3, 9), citation_count=40000),
        Paper(title="LightGBM: Highly Efficient Gradient Boosting",
              authors=["Ke", "Meng"], abstract="Histogram-based boosting.",
              url="http://x/2", source="semantic_scholar", paper_id="s2-2",
              published=date(2017, 12, 4), citation_count=9000),
        Paper(title="A Survey of Reinforcement Learning",
              authors=["Doe"], abstract="Unrelated topic about RL.",
              url="http://x/3", source="arxiv", arxiv_id="2001.00001",
              published=date(2020, 1, 1), citation_count=10),
    ]


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()
