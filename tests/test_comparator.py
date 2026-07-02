"""Tests for Module 10 — comparative-analysis framework (scripted LLM, offline)."""

from aria.intelligence.comparator import Comparator
from aria.models import PaperSummary
from tests.helpers import FakeLLM


def _summary(tag: str) -> PaperSummary:
    return PaperSummary(
        problem=f"problem-{tag}", method=f"method-{tag}", results=f"results-{tag}",
        limitations=f"limits-{tag}", future_directions=f"future-{tag}",
    )


def _summaries(papers):
    return {papers[0].uid: _summary("a"), papers[1].uid: _summary("b")}


def test_builds_rows_from_summaries(sample_papers):
    llm = FakeLLM(structured_reply={"differences": ["d1", "d2"]})
    result = Comparator(llm=llm).compare(sample_papers[:2], _summaries(sample_papers))

    assert result.paper_uids == [sample_papers[0].uid, sample_papers[1].uid]
    assert result.rows[sample_papers[0].uid]["method"] == "method-a"
    assert result.rows[sample_papers[1].uid]["problem"] == "problem-b"
    assert result.key_differences == ["d1", "d2"]      # one synthesis call


def test_synthesise_off_skips_llm(sample_papers):
    llm = FakeLLM(structured_reply={"differences": ["should not appear"]})
    result = Comparator(llm=llm).compare(
        sample_papers[:2], _summaries(sample_papers), synthesise=False
    )
    assert result.key_differences == []
    assert llm.calls == 0                              # table-only: no quota spent


def test_only_summarised_papers_are_compared(sample_papers):
    # Third paper has no summary -> excluded from the comparison.
    llm = FakeLLM(structured_reply={"differences": []})
    result = Comparator(llm=llm).compare(sample_papers, _summaries(sample_papers))
    assert len(result.paper_uids) == 2


def test_synthesis_failure_degrades_to_table(sample_papers):
    llm = FakeLLM(fail_times=99)                       # every LLM call raises
    result = Comparator(llm=llm).compare(sample_papers[:2], _summaries(sample_papers))
    assert result.key_differences == []               # graceful: table still built
    assert result.rows                                 # rows are still present


def test_render_markdown(sample_papers):
    llm = FakeLLM(structured_reply={"differences": ["alpha"]})
    result = Comparator(llm=llm).compare(sample_papers[:2], _summaries(sample_papers))
    md = Comparator().render_markdown(result, sample_papers[:2])
    assert "Dimension" in md
    assert "method-a" in md
    assert "alpha" in md
