"""Session comparison script: segment splitting and metric aggregation."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "compare_sessions.py"


@pytest.fixture()
def cs():
    spec = importlib.util.spec_from_file_location("compare_sessions", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _ev(kind: str, **data) -> dict:
    return {"ts": "2026-10-01T10:00:00", "type": kind, "session_id": "s1", "data": data}


def _two_runs() -> list[dict]:
    return [
        _ev("session.started", request="first", model="m1"),
        _ev("llm.call", role="worker", tokens_prompt=100, tokens_generated=10,
            total_ms=2000, prefill_ms=500, model_used="m1"),
        _ev("tool.called", role="worker", tool="read_file", args=None,
            args_keys=["file_path"]),
        _ev("tool.called", role="worker", tool="read_file", args=None,
            args_keys=["file_path", "offset", "limit"]),
        _ev("tool.called", role="worker", tool="search_grep", args=None, args_keys=["query"]),
        _ev("mission.complete", status="passed", milestones_passed=1, milestones_total=1,
            total_elapsed_ms=5000),
        _ev("session.started", request="second", model="m1"),
        _ev("llm.call", role="reviewer", tokens_prompt=50, tokens_generated=5,
            total_ms=1000, prefill_ms=100, tokens_estimated=True),
        _ev("mission.complete", status="failed", milestones_passed=0, milestones_total=0,
            total_elapsed_ms=1000),
    ]


def test_split_segments_by_session_started_and_mission_complete(cs) -> None:
    segments = cs.split_segments("s1", _two_runs())
    assert [s.key for s in segments] == ["s1#1", "s1#2"]
    assert segments[0].request == "first"
    assert segments[1].request == "second"
    assert segments[0].events[-1]["type"] == "mission.complete"


def test_unterminated_run_is_split_by_next_session_started(cs) -> None:
    events = [
        _ev("session.started", request="a"),
        _ev("llm.call", role="worker", tokens_prompt=1),
        _ev("session.started", request="b"),
    ]
    segments = cs.split_segments("s1", events)
    assert [s.request for s in segments] == ["a", "b"]


def test_segment_metrics_sums_tokens_tools_and_reads(cs) -> None:
    first = cs.split_segments("s1", _two_runs())[0]
    m = cs.segment_metrics(first.events)
    assert m["status"] == "passed"
    assert m["model"] == "m1"
    assert m["llm_calls"] == 1
    assert m["prompt_tokens"] == 100
    assert m["generated_tokens"] == 10
    assert m["llm_seconds"] == pytest.approx(2.0)
    assert m["tool_calls"] == 3
    assert m["tool_calls_by_name"] == {"read_file": 2, "search_grep": 1}
    assert m["reads_without_limit"] == 1
    assert m["reads_with_offset"] == 1
    assert m["role_tokens"]["worker"]["prompt"] == 100


def test_segment_metrics_counts_estimated_calls(cs) -> None:
    second = cs.split_segments("s1", _two_runs())[1]
    m = cs.segment_metrics(second.events)
    assert m["estimated_calls"] == 1
    assert m["status"] == "failed"


def test_args_null_events_do_not_crash(cs) -> None:
    events = [_ev("tool.called", role="ask", tool="read_file", args=None)]
    m = cs.segment_metrics(events)
    assert m["reads_without_limit"] == 1


def test_load_and_list_and_compare(cs, tmp_path: Path, capsys) -> None:
    sessions = tmp_path / "sessions"
    (sessions / "s1").mkdir(parents=True)
    (sessions / "s1" / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in _two_runs()) + "\nnot json\n", encoding="utf-8"
    )
    assert cs.main(["--sessions-dir", str(sessions), "list"]) == 0
    listed = capsys.readouterr().out
    assert "s1#1" in listed and "s1#2" in listed

    pairs = tmp_path / "pairs.csv"
    pairs.write_text("task,baseline,candidate\nt1,s1#1,s1#2\n", encoding="utf-8")
    assert cs.main(["--sessions-dir", str(sessions), "compare", "--pairs", str(pairs)]) == 0
    report = capsys.readouterr().out
    assert "| t1 | prompt tokens |" in report
    assert "## Totals" in report
    assert "estimated token counts" in report


def test_compare_reports_missing_segment(cs, tmp_path: Path) -> None:
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("task,baseline,candidate\nt1,nope#1,nope#2\n", encoding="utf-8")
    assert cs.main(["--sessions-dir", str(tmp_path), "compare", "--pairs", str(pairs)]) == 1
