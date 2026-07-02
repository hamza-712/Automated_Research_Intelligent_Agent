"""Tests for the CLI argument parsing and dispatch (offline)."""

from aria.cli import build_parser, main


def test_parse_run_with_seeds():
    args = build_parser().parse_args(["run", "topic a", "topic b"])
    assert args.command == "run"
    assert args.seeds == ["topic a", "topic b"]
    assert args.gemini is False
    assert args.every is None


def test_parse_run_flags():
    args = build_parser().parse_args(
        ["run", "--gemini", "--max-summaries", "2", "--max-queries", "3", "x"]
    )
    assert args.gemini is True
    assert args.max_summaries == 2
    assert args.max_queries == 3
    assert args.seeds == ["x"]


def test_parse_recent_and_digests():
    assert build_parser().parse_args(["recent"]).command == "recent"
    assert build_parser().parse_args(["digests"]).command == "digests"


def test_parse_show():
    args = build_parser().parse_args(["show"])
    assert args.command == "show" and args.name is None
    args = build_parser().parse_args(["show", "my-digest.json"])
    assert args.name == "my-digest.json"


def test_main_with_no_command_returns_nonzero():
    # No subcommand prints help and signals misuse; must not touch the network.
    assert main([]) == 1
