"""Model-facing tool result rendering (text vs legacy JSON)."""

from __future__ import annotations

import json

import pytest

from src.agents.tool_diagnostics import compact_tool_result
from src.agents.tool_feedback import render_tool_body, render_tool_feedback
from src.settings import get_settings


@pytest.fixture()
def ctx(monkeypatch):
    context = get_settings().runtime.context
    monkeypatch.setattr(context, "text_tool_results", True)
    monkeypatch.setattr(context, "tool_result_max_chars", 4000)
    monkeypatch.setattr(context, "grep_max_line_chars", 200)
    return context


def _read_result(lines: list[str], *, start: int = 1, truncated: bool = False,
                 next_offset: int | None = None) -> dict:
    content = "".join(lines)
    end = start + len(lines) - 1 if lines else start - 1
    return {
        "success": True,
        "content": content,
        "start_line": start,
        "end_line": end,
        "total_lines": 500,
        "truncated": truncated,
        "next_offset": next_offset,
        "workspace_relative_path": "src/app.py",
        "path": "/abs/src/app.py",
        "cwd": "/abs",
    }


def test_flag_off_matches_legacy_wrapping_exactly(ctx, monkeypatch) -> None:
    monkeypatch.setattr(ctx, "text_tool_results", False)
    result = {"success": False, "error": "boom", "path": "/x"}
    expected = f"Tool result for `read_file`:\n```json\n{compact_tool_result(result)}\n```"
    assert render_tool_feedback("read_file", result) == expected


def test_flag_off_keeps_hint_inside_json_then_appends_hint(ctx, monkeypatch) -> None:
    monkeypatch.setattr(ctx, "text_tool_results", False)
    result = {"success": True, "hint": "do X"}
    body = compact_tool_result(result) + "\n\nHint: do X"
    expected = f"Tool result for `run_checks`:\n```json\n{body}\n```"
    assert render_tool_feedback("run_checks", result, hint="do X") == expected


def test_read_file_is_plain_text_with_range_header(ctx) -> None:
    lines = [f"x = {i}  # he said \"hi\"\n" for i in range(1, 11)]
    block = render_tool_feedback("read_file", _read_result(lines))
    assert block.startswith("Tool result for `read_file`:\n```text\nsrc/app.py L1-10 of 500\n")
    assert '\\"' not in block and "\\n" not in block
    assert '"cwd"' not in block and "/abs/" not in block
    assert 'he said "hi"' in block


def test_read_file_truncation_marker_and_cut_on_line_boundary(ctx) -> None:
    lines = [f"line {i:04d} " + "x" * 80 + "\n" for i in range(1, 60)]
    result = _read_result(lines, truncated=True, next_offset=60)
    lang, body = render_tool_body("read_file", result, limit=1200)
    assert lang == "text"
    assert len(body) <= 1200
    kept = [ln for ln in body.splitlines() if ln.startswith("line ")]
    assert kept and all(ln.endswith("x" * 80) for ln in kept)
    # Header and footer must describe exactly the lines that were kept.
    last_kept = int(kept[-1].split()[1])
    assert body.splitlines()[0] == f"src/app.py L1-{last_kept} of 500"
    assert body.splitlines()[-1] == f"[truncated - continue with read_file offset={last_kept + 1}]"


def test_read_file_within_budget_keeps_tool_footer(ctx) -> None:
    lines = [f"v{i}\n" for i in range(1, 6)]
    result = _read_result(lines, truncated=True, next_offset=6)
    lang, body = render_tool_body("read_file", result, limit=4000)
    assert body.splitlines()[-1] == "[truncated - continue with read_file offset=6]"
    assert body.splitlines()[0] == "src/app.py L1-5 of 500"


def test_failure_results_are_compact_json_without_noise_keys(ctx) -> None:
    result = {"success": False, "error": "File not found: a.py", "path": "/abs", "cwd": "/abs"}
    lang, body = render_tool_body("read_file", result)
    assert lang == "json"
    assert json.loads(body) == {"success": False, "error": "File not found: a.py"}


def test_shell_tools_keep_cwd_in_json(ctx) -> None:
    result = {"success": True, "returncode": 0, "stdout": "ok", "cwd": "/w"}
    lang, body = render_tool_body("run_shellscript", result)
    assert lang == "json"
    assert json.loads(body)["cwd"] == "/w"


def test_fence_grows_when_body_contains_backticks(ctx) -> None:
    lines = ["```python\n", "print(1)\n", "```\n"]
    block = render_tool_feedback("read_file", _read_result(lines))
    assert block.split("\n")[0] == "Tool result for `read_file`:"
    assert block.split("\n")[1] == "````text"
    assert block.rstrip().endswith("````")


def test_grep_renders_counts_context_and_files_only(ctx) -> None:
    grep = {
        "success": True,
        "query": "def run",
        "matches": [
            {"file": "src/a.py", "line_no": "10", "text": "def run():"},
            {"file": "src/b.py", "line_no": "4", "text": "    run()"},
        ],
        "match_count": 2,
        "total_matches": 5,
        "total_files": 2,
        "context_lines": {"src/a.py": {"9": "# runner", "11": "    return 1"}},
    }
    block = render_tool_feedback("search_grep", grep)
    assert "search_grep `def run`: 5 matching lines in 2 files (showing 2)" in block
    assert "  9- # runner" in block
    assert "  10: def run():" in block
    assert "  11- " in block and "return 1" in block
    assert "src/b.py\n  4: " in block

    files_only = {
        "success": True, "query": "x", "files": [{"file": "a.py", "count": 3}],
        "match_count": 1, "total_matches": 3, "total_files": 1,
    }
    block = render_tool_feedback("search_grep", files_only)
    assert "a.py (3)" in block


def test_list_directory_text_header(ctx) -> None:
    result = {"success": True, "tree": "./\n└── a.py", "count": 1, "truncated": False}
    lang, body = render_tool_body("list_directory", result)
    assert lang == "text"
    assert body.startswith("1 entries\n./")


def test_ask_feedback_masks_secrets(ctx) -> None:
    from src.agents.ask import _ask_feedback_block

    lines = ["API_KEY = 'x'\n", "api_key=sk_abcdefgh123\n"]
    block = _ask_feedback_block("read_file", _read_result(lines))
    assert "sk_abcdefgh123" not in block
    assert "[REDACTED]" in block


def test_multiple_gaps_and_continuation_use_original_line_numbers(ctx):
    from src.agents.tool_feedback import render_read_block

    result = _read_result([f"value_{n:03} = {n}\n" for n in range(1, 101)])
    visible = {*range(1, 11), *range(21, 41), *range(51, 61), *range(75, 96)}
    full = render_read_block("read_file", result, visible, limit=4000)
    assert full.referenced == visible
    assert full.shown == set(range(1, 101)) - visible
    assert "L1-10, L21-40, L51-60, L75-95" in full.text
    for gap in ["L11-20", "L41-50", "L61-74", "L96-100"]:
        assert gap in full.text
    assert "value_025" not in full.text
    page = render_read_block("read_file", result, visible, limit=450)
    assert len(page.text) <= 450
    assert page.referenced == visible
    assert page.next_offset == min(full.shown - page.shown)
    assert f"offset={page.next_offset}]" in page.text
    assert page.shown == {n for n in full.shown if f"value_{n:03} =" in page.text}


def test_renderer_does_not_credit_partial_or_redacted_lines(ctx):
    from src.agents.tool_feedback import render_read_block

    result = _read_result(["keep\n", "password=secret123\n", "tail\n"])
    page = render_read_block("read_file", result, set(), limit=4000, mask=True)
    assert page.shown == {1, 3} and "secret123" not in page.text
    long = _read_result(["a" * 5000 + "\n", "second\n"], start=20)
    clipped = render_read_block("read_file", long, set(), limit=190)
    assert not clipped.shown and clipped.next_offset == 20
    assert "offset=20]" in clipped.text and len(clipped.text) <= 190
