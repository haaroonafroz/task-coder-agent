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


def test_cache_share_weights_only_compatible_measurements(cs):
    events = [
        _ev("llm.stream.end", tokens_prompt=100, tokens_cached=100),
        _ev("llm.call", tokens_prompt=100, tokens_cached=0, tokens_prefill=100,
            ttft_ms=0, prefill_ms=100, server_prompt_ms=0),
        _ev("llm.call", tokens_prompt=900, tokens_cached=800, tokens_prefill=100,
            tokens_estimated=True, tokens_prompt_source="usage.prompt_tokens"),
        _ev("llm.call", tokens_prompt=10, tokens_estimated=True, tokens_cached=9),
        _ev("llm.call", tokens_prompt=10, tokens_cached=1, tokens_prompt_source="estimated"),
        _ev("llm.call", tokens_prompt=10, tokens_cached=11),
        _ev("llm.call", tokens_prompt=10, tokens_cached=5, tokens_prefill=2),
        _ev("llm.call", tokens_prompt=10, tokens_cached=None, ttft_ms=None, prefill_ms=50),
        _ev("llm.call", tokens_prompt=0, tokens_cached=0),
    ]
    m = cs.segment_metrics(events)
    assert m["llm_calls"] == 8
    assert m["measured_calls"] == 2 and m["measured_prompt"] == 1000
    assert m["cache_share"] == pytest.approx(0.8)
    assert m["calls"][0]["ttft"] == m["calls"][0]["server"] == 0
    assert m["calls"][-2]["ttft"] is None


def test_legacy_call_has_no_cache_or_server_time(cs):
    metrics = cs.segment_metrics(_two_runs()[:2])
    assert metrics["cache_share"] is metrics["cached_tokens"] is None
    assert metrics["measured_calls"] == 0
    assert metrics["calls"][0]["ttft"] == 500
    assert metrics["calls"][0]["server"] is None


def test_duplicate_read_fingerprints_exclude_source_and_distinguish_edits(cs):
    from src.agents.tool_diagnostics import event_diagnostics

    def read(content):
        result = dict(success=True, workspace_relative_path="private-name.py",
                      content=content, start_line=1, end_line=3)
        info = event_diagnostics("read_file", {}, result, 0)
        assert content not in json.dumps(info) and "private-name" not in json.dumps(info)
        return _ev("tool.result", tool="read_file", success=True, **info)

    call = _ev("llm.call", role="worker")
    m = cs.segment_metrics([
        call, read("original"), call, read("original"), call, read("modified"),
        call, _ev("tool.result", tool="read_symbol", success=True, unchanged=True),
        _ev("llm.call", role="reviewer"), read("original"),
    ])
    assert [c["duplicates"] for c in m["calls"]] == [0, 1, 0, 1, 0]
    assert [c["suppressed"] for c in m["calls"]] == [0, 0, 0, 1, 0]


def test_compare_conditions_and_separate_cache_states(cs, tmp_path, capsys):
    folder = tmp_path / "logs"
    folder.mkdir()
    events = []
    for model, cached in [("a", 0), ("a", 10), ("a", 90), ("a", 100), ("b", 50)]:
        events.extend([
            _ev("session.started", request="task", model=model),
            _ev("llm.call", tokens_prompt=100, tokens_cached=cached, tokens_prefill=100-cached,
                ttft_ms=5, server_prompt_ms=2, model_used=model),
            _ev("mission.complete", status="passed", total_elapsed_ms=200),
        ])
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("task,baseline,candidate\ncold,logs#1,logs#2\nwarm,logs#3,logs#4\nbad,logs#1,logs#5\n")
    meta = tmp_path / "meta.csv"
    meta.write_text(
        "segment,cache_state,workspace_revision,settings_id,server_build,template,sampling\n"
        "logs#1,cold,rev1,s1,b1,t1,p1\nlogs#2,cold,rev1,s1,b1,t1,p1\n"
        "logs#3,warm,rev1,s1,b1,t1,p1\nlogs#4,warm,rev1,s1,b1,t1,p1\n"
        "logs#5,warm,rev2,s2,b2,t2,p2\n"
    )
    assert cs.main(["compare", "--sessions-dir", str(tmp_path), "--pairs", str(pairs),
                    "--metadata", str(meta), "--calls"]) == 0
    report = capsys.readouterr().out
    for key in ["models", *cs.CONDITIONS]:
        assert key + " differ" in report
    totals = report.split("## Totals")[1]
    assert "| cache share | 0.00% | 10.00% |" in totals
    assert "| cache share | 90.00% | 100.00% |" in totals
    assert "Excluded from totals" in totals
    assert "TTFT ms" in report and "Server prompt ms" in report
    assert cs.main(["show", "logs#1", "--sessions-dir", str(tmp_path)]) == 0
    assert "0.00% over 1/1" in capsys.readouterr().out


def test_offline_replays_are_repeatable_and_exercise_real_tools(cs, tmp_path, capsys, monkeypatch):
    from scripts import replay_context

    monkeypatch.setattr(replay_context, "call_llm", lambda **kw: pytest.fail("unexpected provider"))
    runs = []
    for label in ("first", "second"):
        assert replay_context.main(["--output", str(tmp_path / label)]) == 0
        runs.append(capsys.readouterr().out)
    assert runs[0] == runs[1]
    segments = cs.load_segments(tmp_path)
    review, retry, edit = [cs.segment_metrics(segments[f"first#{i}"].events) for i in (1, 2, 3)]
    assert [m["llm_calls"] for m in (review, retry, edit)] == [12, 4, 6]
    assert all(m["status"] == "passed" and m["cache_share"] is None for m in (review, retry, edit))
    assert [call["prefix"] for call in review["calls"]] == [0, *range(1, 22, 2)]
    assert retry["calls"][2]["suppressed"] == 1
    reads = [e["data"] for e in segments["first#3"].events
             if e["type"] == "tool.result" and e["data"]["tool"] == "read_file"]
    assert [(r["new_lines"], r["visible_lines"]) for r in reads] == [
        (50, 0), (25, 25), (0, 50), (50, 0),
    ]
    assert edit["calls"][2]["suppressed"] == 1
    assert edit["calls"][4]["tracked"] == 1 and edit["calls"][4]["duplicates"] == 0


def test_live_probe_uses_real_telemetry_and_discards_model_actions(cs, tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from types import SimpleNamespace
    from scripts import replay_context
    from src.settings import MissionsSettings, ProviderConfig

    settings = MissionsSettings()
    settings.llm.providers = [ProviderConfig(id="demo", base_url="http://example.invalid/v1")]
    monkeypatch.setattr(replay_context, "get_settings", lambda: settings)
    client = MagicMock()
    client.chat.completions.create.return_value = [SimpleNamespace(
        choices=[], usage={"prompt_tokens": 10, "completion_tokens": 1},
        timings={"cache_n": 8, "prompt_n": 2, "prompt_ms": 3},
    )]
    monkeypatch.setattr("src.llm_client._build_client", lambda cfg: client)
    assert replay_context.main(["--scenario", "edit", "--provider", "demo", "--cache-state",
                                "cold", "--output", str(tmp_path / "live")]) == 0
    m = cs.segment_metrics(cs.load_segments(tmp_path)["live#1"].events)
    assert m["status"] == "passed"
    assert m["cache_share"] == pytest.approx(0.8) and m["measured_calls"] == 6
    assert all(c["fresh"] == 2 and c["server"] == 3 for c in m["calls"])
    assert client.chat.completions.create.call_count == 6
    assert all(c.kwargs["max_tokens"] == 1 for c in client.chat.completions.create.call_args_list)


def test_compare_totals_use_token_weighting_across_pairs(cs, tmp_path, capsys):
    folder = tmp_path / "bench"
    folder.mkdir()
    events = []
    for prompt, cached in [(10, 10), (10, 0), (90, 0), (90, 45)]:
        events.extend([
            _ev("session.started", request="task", model="m", cache_state="cold"),
            _ev("llm.call", tokens_prompt=prompt, tokens_cached=cached, tokens_prefill=prompt-cached),
            _ev("mission.complete", status="passed"),
        ])
    (folder / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("task,baseline,candidate\na,bench#1,bench#2\nb,bench#3,bench#4\n")
    args = ["compare", "--sessions-dir", str(tmp_path), "--pairs", str(pairs)]
    assert cs.main(args) == 0
    totals = capsys.readouterr().out.split("## Totals")[1]
    assert "| cache share | 10.00% | 45.00% |" in totals
    assert "| fresh tokens | 90 | 55 |" in totals
    assert "| cache coverage | 2/2 | 2/2 |" in totals
    assert "unverified" in totals
    meta = tmp_path / "meta.csv"
    meta.write_text("segment,cache_state\nbench#1,warm\n")
    assert cs.main([*args, "--metadata", str(meta)]) == 1
    assert "conflicting cache_state" in capsys.readouterr().out
