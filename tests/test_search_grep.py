"""search_grep: totals, context, files_only, glob, ignore_case, Python fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import src.tools.system_ops as system_ops
from src.settings import get_settings
from src.tools.paths import reset_workspace_root, set_workspace_root
from src.tools.system_ops import search_grep


@pytest.fixture()
def ws(tmp_path: Path):
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("def run():\n    pass\n\ndef run_again():\n    return 1\n", encoding="utf-8")
    (root / "src" / "b.txt").write_text("run here\n", encoding="utf-8")
    (root / ".venv" / "lib").mkdir(parents=True)
    (root / ".venv" / "lib" / "skip.py").write_text("def run():\n    pass\n", encoding="utf-8")
    set_workspace_root(root)
    try:
        yield root
    finally:
        reset_workspace_root()


def _event(kind: str, path: str, line: int, text: str) -> str:
    return json.dumps({"type": kind, "data": {
        "path": {"text": path}, "lines": {"text": text + "\n"}, "line_number": line,
    }})


def test_totals_and_cap_come_from_rg_summary(ws, monkeypatch) -> None:
    stdout = "\n".join([
        _event("match", "./src/a.py", 1, "def run():"),
        _event("match", "./src/a.py", 4, "def run_again():"),
        json.dumps({"type": "summary", "data": {"stats": {
            "matched_lines": 7, "searches_with_match": 2,
        }}}),
    ])
    monkeypatch.setattr(system_ops, "_run_argv", lambda *a, **k: {"returncode": 0, "stdout": stdout, "stderr": ""})
    get_settings().runtime.context  # touch
    result = search_grep("run", ".", max_results=1)
    assert result["success"] is True
    assert result["match_count"] == 1
    assert result["total_matches"] == 7
    assert result["total_files"] == 2
    assert result["truncated"] is True
    assert result["matches"][0] == {"file": "src/a.py", "line_no": "1", "text": "def run():"}


def test_context_lines_are_returned_for_shown_files(ws, monkeypatch) -> None:
    stdout = "\n".join([
        _event("context", "./src/a.py", 2, "    pass"),
        _event("match", "./src/a.py", 1, "def run():"),
        _event("context", "./src/z.py", 9, "not shown"),
        json.dumps({"type": "summary", "data": {"stats": {"matched_lines": 1, "searches_with_match": 1}}}),
    ])
    monkeypatch.setattr(system_ops, "_run_argv", lambda *a, **k: {"returncode": 0, "stdout": stdout, "stderr": ""})
    result = search_grep("run", ".", context=1)
    assert result["context_lines"] == {"src/a.py": {"2": "    pass"}}


def test_files_only_parses_counts(ws, monkeypatch) -> None:
    captured: dict = {}

    def fake(argv, **kwargs):
        captured["argv"] = argv
        return {"returncode": 0, "stdout": "./src/a.py:3\n./src/b.txt:1\n", "stderr": ""}

    monkeypatch.setattr(system_ops, "_run_argv", fake)
    result = search_grep("run", ".", files_only=True)
    assert "--count-matches" in captured["argv"]
    assert result["files"] == [{"file": "src/a.py", "count": 3}, {"file": "src/b.txt", "count": 1}]
    assert result["total_matches"] == 4


def test_query_starting_with_dash_is_passed_after_separator(ws, monkeypatch) -> None:
    captured: dict = {}

    def fake(argv, **kwargs):
        captured["argv"] = argv
        return {"returncode": 1, "stdout": "", "stderr": ""}

    monkeypatch.setattr(system_ops, "_run_argv", fake)
    search_grep("-verbose", ".")
    argv = captured["argv"]
    assert argv[argv.index("-verbose") - 1] == "--"


def test_glob_and_ignore_case_are_forwarded_to_rg(ws, monkeypatch) -> None:
    captured: dict = {}

    def fake(argv, **kwargs):
        captured["argv"] = argv
        return {"returncode": 1, "stdout": "", "stderr": ""}

    monkeypatch.setattr(system_ops, "_run_argv", fake)
    search_grep("run", ".", glob="*.py", ignore_case=True)
    argv = captured["argv"]
    assert "--ignore-case" in argv
    assert argv[argv.index("--glob") + 1] == "*.py"


def test_python_fallback_skips_venv_and_honours_options(ws, monkeypatch) -> None:
    monkeypatch.setattr(system_ops, "_run_argv", lambda *a, **k: {"returncode": 2, "stdout": "", "stderr": "boom"})
    everything = search_grep("RUN", ".", ignore_case=True, context=1)
    files = {m["file"] for m in everything["matches"]}
    assert files == {"src/a.py", "src/b.txt"}
    assert everything["total_matches"] == 3
    assert everything["context_lines"]["src/a.py"]["2"] == "    pass"

    only_py = search_grep("run", ".", glob="*.py")
    assert {m["file"] for m in only_py["matches"]} == {"src/a.py"}

    counts = search_grep("run", ".", files_only=True)
    assert {item["file"]: item["count"] for item in counts["files"]} == {"src/a.py": 2, "src/b.txt": 1}


def test_real_ripgrep_end_to_end(ws) -> None:
    result = search_grep("def run", "src")
    assert result["success"] is True, result
    assert result["total_matches"] == 2
    assert {m["file"] for m in result["matches"]} == {"src/a.py"}
    counts = search_grep("run", ".", files_only=True)
    assert counts["success"] is True, counts
    assert {item["file"] for item in counts["files"]} >= {"src/a.py"}


def test_legacy_default_cap_when_text_results_disabled(ws, monkeypatch) -> None:
    context = get_settings().runtime.context
    monkeypatch.setattr(context, "text_tool_results", False)
    monkeypatch.setattr(system_ops, "_run_argv", lambda *a, **k: {"returncode": 1, "stdout": "", "stderr": ""})
    result = search_grep("x", ".")
    assert result["success"] is True
