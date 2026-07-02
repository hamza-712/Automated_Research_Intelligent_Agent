"""Tests for Module 8 — critical summariser (scripted LLM, offline)."""

from aria.intelligence.summariser import Summariser
from tests.helpers import FakeLLM

_GOOD = {
    "problem": "p", "method": "m", "results": "r",
    "limitations": "l", "future_directions": "f",
    "key_contribution": "k", "relevance_to_client": "rel",
}


def test_summarise_returns_validated_summary(sample_papers):
    llm = FakeLLM(structured_reply=_GOOD)
    s = Summariser(llm=llm).summarise(sample_papers[0])
    assert s.problem == "p"
    assert s.relevance_to_client == "rel"


def test_summarise_many_skips_failures(sample_papers, monkeypatch):
    llm = FakeLLM(structured_reply=_GOOD)
    summariser = Summariser(llm=llm)

    # make the middle paper fail, others succeed
    real = summariser.summarise
    calls = {"n": 0}

    def flaky(paper):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return real(paper)

    monkeypatch.setattr(summariser, "summarise", flaky)
    out = summariser.summarise_many(sample_papers)
    assert len(out) == len(sample_papers) - 1  # one failure dropped, rest kept


def test_prompt_includes_client_context(sample_papers):
    llm = FakeLLM(structured_reply=_GOOD)
    s = Summariser(llm=llm)
    prompt = s._build_prompt(sample_papers[0])
    assert "G-Research" in prompt
    assert sample_papers[0].title in prompt


def test_prompt_asks_for_dataset_dimension(sample_papers):
    # Sprint 5 / proposal alignment: dataset is one of the six critical dimensions.
    prompt = Summariser(llm=FakeLLM(structured_reply=_GOOD))._build_prompt(sample_papers[0])
    assert "dataset" in prompt.lower()
