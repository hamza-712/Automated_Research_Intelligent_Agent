"""Tests for Module 12 — the read-only dashboard (offline, via TestClient).

Skipped if fastapi isn't installed. Uses a temp digests directory so no server,
network, or real data is touched.
"""

from datetime import date

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from aria.api import create_app  # noqa: E402
from aria.models import (  # noqa: E402
    ChainNode,
    ComparisonResult,
    DailyDigest,
    Paper,
    PaperSummary,
)

_NAME = "XGBoost-20260101-000000.json"
_DIMS = ["problem", "method", "results", "limitations", "future_directions"]


def _digest() -> DailyDigest:
    p1 = Paper(title="XGBoost", abstract="gradient boosting", url="http://x/1",
               source="arxiv", arxiv_id="1603.02754", published=date(2016, 3, 9))
    p2 = Paper(title="LightGBM", abstract="histogram boosting", url="http://x/2",
               source="arxiv", arxiv_id="1706.09516", published=date(2017, 12, 4))
    summaries = {
        p1.uid: PaperSummary(problem="the-problem", method="m", dataset="ImageNet",
                             results="r", limitations="l", future_directions="f"),
        p2.uid: PaperSummary(problem="faster", method="m2", dataset="Higgs",
                             results="r2", limitations="l2", future_directions="f2"),
    }
    chain = [
        ChainNode(paper_uid=p1.uid, title=p1.title, year=2016),
        ChainNode(paper_uid=p2.uid, title=p2.title, year=2017, parent_uid=p1.uid,
                  relation_to_parent="extends", similarity=0.81, confidence=0.72,
                  confidence_tier="Candidate", provenance=["similarity", "llm"],
                  explanation="adds a histogram split-finder"),
    ]
    comparison = ComparisonResult(
        paper_uids=[p1.uid, p2.uid],
        rows={p1.uid: {d: f"{d}-a" for d in _DIMS},
              p2.uid: {d: f"{d}-b" for d in _DIMS}},
        key_differences=["diff-A"],
    )
    return DailyDigest(seed="XGBoost", fetched_count=2, new_count=2,
                       new_papers=[p1, p2], summaries=summaries, chain=chain,
                       comparison=comparison)


@pytest.fixture
def client(tmp_path):
    (tmp_path / _NAME).write_text(_digest().model_dump_json(), encoding="utf-8")
    return TestClient(create_app(digest_dir=tmp_path))


def test_index_lists_digests(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "XGBoost" in r.text
    assert _NAME in r.text
    assert "2 new" in r.text


def test_index_empty(tmp_path):
    r = TestClient(create_app(digest_dir=tmp_path / "none")).get("/")
    assert r.status_code == 200
    assert "No digests yet" in r.text


def test_digest_view_renders_everything(client):
    r = client.get(f"/digest/{_NAME}")
    assert r.status_code == 200
    assert "the-problem" in r.text          # summary card
    assert "Dataset" in r.text              # six-dimension summary
    assert "ImageNet" in r.text             # dataset value rendered
    assert "extends" in r.text              # chain relation type
    assert "Candidate" in r.text            # confidence tier badge
    assert "adds a histogram split-finder" in r.text  # edge explanation
    assert "diff-A" in r.text               # comparison key difference
    assert "Coverage" in r.text             # metric chip label


def test_api_digests_json(client):
    data = client.get("/api/digests").json()
    assert data and data[0]["seed"] == "XGBoost"
    assert data[0]["new"] == 2


def test_api_digest_detail(client):
    body = client.get(f"/api/digest/{_NAME}").json()
    assert body["digest"]["seed"] == "XGBoost"
    assert body["metrics"]["chain"]["temporal_consistency"] == 1.0


def test_non_json_name_rejected(client):
    assert client.get("/api/digest/evil.txt").status_code == 400


def test_missing_digest_404(client):
    assert client.get("/digest/nope.json").status_code == 404


def test_html_is_escaped(tmp_path):
    d = _digest()
    d.seed = "<script>alert(1)</script>"
    (tmp_path / "x.json").write_text(d.model_dump_json(), encoding="utf-8")
    r = TestClient(create_app(digest_dir=tmp_path)).get("/digest/x.json")
    assert "<script>alert(1)</script>" not in r.text     # escaped, not injected
    assert "&lt;script&gt;" in r.text
