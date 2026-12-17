"""File outline, symbol lookup, references and symbol reads backed by the code index."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.tool_feedback import render_tool_body
from src.code_index import sync
from src.settings import get_settings
from src.tools import code_nav
from src.tools.code_nav import file_outline, find_references, find_symbol, read_symbol
from src.tools.paths import reset_workspace_root, set_workspace_root
from src.tools.tool_contracts import normalize_tool_args


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(get_settings().runtime.context, "code_index_min_source_files", 1)
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text(
        "def alpha(x):\n"
        "    return x + 1\n"
        "\n"
        "\n"
        "class Box:\n"
        "    def size(self):\n"
        "        return alpha(1)\n",
        encoding="utf-8",
    )
    (root / "pkg" / "b.py").write_text(
        "from pkg.a import alpha\n"
        "\n"
        "\n"
        "def beta():\n"
        "    return alpha(2)\n",
        encoding="utf-8",
    )
    # Calls alpha without importing it: should rank after the importer.
    (root / "pkg" / "c.py").write_text(
        "def gamma():\n"
        "    return alpha(3)\n",
        encoding="utf-8",
    )
    set_workspace_root(root)
    sync._count_cache.clear()
    code_nav._last_sync.clear()
    try:
        yield root
    finally:
        reset_workspace_root()


@pytest.fixture()
def disabled_repo(repo: Path, monkeypatch):
    monkeypatch.setattr(get_settings().runtime.context, "code_index_min_source_files", 999)
    sync._count_cache.clear()
    yield repo


def test_outline_lists_classes_and_methods_with_ranges(repo: Path) -> None:
    result = file_outline("pkg/a.py")
    assert result["success"] is True
    assert result["total_lines"] == 7
    kinds = [(s["kind"], s["qualname"], s["start_line"], s["end_line"]) for s in result["symbols"]]
    assert ("function", "alpha", 1, 2) in kinds
    assert ("class", "Box", 5, 7) in kinds
    assert ("method", "Box.size", 6, 7) in kinds


def test_outline_rejects_non_python_files(repo: Path) -> None:
    (repo / "notes.md").write_text("# hi\n", encoding="utf-8")
    result = file_outline("notes.md")
    assert result["success"] is False
    assert "read_file" in result["error"]


def test_find_symbol_returns_path_and_range(repo: Path) -> None:
    result = find_symbol("alpha")
    assert result["success"] is True
    assert result["total"] == 1
    match = result["matches"][0]
    assert match["path"] == "pkg/a.py"
    assert match["start_line"] == 1


def test_find_symbol_kind_filter(repo: Path) -> None:
    assert find_symbol("Box", kind="class")["total"] == 1
    assert find_symbol("Box", kind="function")["total"] == 0


def test_find_references_orders_importers_first_and_skips_definition(repo: Path) -> None:
    result = find_references("alpha")
    assert result["success"] is True
    paths = [ref["path"] for ref in result["refs"]]
    assert paths[0] == "pkg/b.py"
    assert "pkg/c.py" in paths
    assert all(not (ref["path"] == "pkg/a.py" and ref["line"] == 1) for ref in result["refs"])
    b_refs = [ref for ref in result["refs"] if ref["path"] == "pkg/b.py"]
    assert [ref["line"] for ref in b_refs] == [1, 5]  # the import, then the call
    call = b_refs[1]
    assert call["text"] == "return alpha(2)"
    assert call["enclosing"] == "beta"


def test_read_symbol_returns_body_only(repo: Path) -> None:
    result = read_symbol("alpha")
    assert result["success"] is True
    assert result["symbol"] == "alpha"
    assert result["start_line"] == 1
    assert result["end_line"] == 2
    assert "return x + 1" in result["content"]
    assert "class Box" not in result["content"]


def test_read_symbol_reports_ambiguity_and_accepts_file_path(repo: Path) -> None:
    (repo / "pkg" / "d.py").write_text("def alpha():\n    return 0\n", encoding="utf-8")
    sync._count_cache.clear()
    code_nav._last_sync.clear()
    ambiguous = read_symbol("alpha")
    assert ambiguous["success"] is False
    assert ambiguous["error"] == "ambiguous"
    assert {c["path"] for c in ambiguous["candidates"]} == {"pkg/a.py", "pkg/d.py"}
    picked = read_symbol("alpha", file_path="pkg/d.py")
    assert picked["success"] is True
    assert picked["workspace_relative_path"] == "pkg/d.py"


def test_read_symbol_missing_name(repo: Path) -> None:
    result = read_symbol("does_not_exist")
    assert result["success"] is False
    assert "No definition" in result["error"]


def test_tools_report_unavailable_when_index_disabled(disabled_repo: Path) -> None:
    for result in (
        file_outline("pkg/a.py"),
        find_symbol("alpha"),
        find_references("alpha"),
        read_symbol("alpha"),
    ):
        assert result["success"] is False
        assert "unavailable" in result["error"]


def test_contracts_accept_schema_and_aliases() -> None:
    normalized = normalize_tool_args("read_symbol", {"symbol": "alpha", "path": "pkg/a.py"})
    assert normalized["name"] == "alpha"
    assert normalized["file_path"] == "pkg/a.py"


def test_renderers_produce_compact_text(repo: Path, monkeypatch) -> None:
    context = get_settings().runtime.context
    monkeypatch.setattr(context, "text_tool_results", True)
    monkeypatch.setattr(context, "tool_result_max_chars", 4000)
    monkeypatch.setattr(context, "grep_max_line_chars", 200)
    _, outline = render_tool_body("file_outline", file_outline("pkg/a.py"))
    assert outline.splitlines()[0].startswith("pkg/a.py (3 symbols")
    assert "  L6-7 def size(self)" in outline

    _, refs = render_tool_body("find_references", find_references("alpha"))
    assert "pkg/b.py:5 [beta] return alpha(2)" in refs

    _, body = render_tool_body("read_symbol", read_symbol("alpha"))
    assert "(alpha)" in body.splitlines()[0]


def test_active_nav_tools_follow_index_availability(repo: Path, monkeypatch) -> None:
    assert code_nav.active_nav_tools() == frozenset(code_nav.CODE_NAV_TOOLS)
    assert "read_symbol" in code_nav.code_nav_tools_md()
    monkeypatch.setattr(get_settings().runtime.context, "code_index_enabled", False)
    sync._count_cache.clear()
    assert code_nav.active_nav_tools() == frozenset()
    assert code_nav.code_nav_tools_md() == ""


def test_symbol_shares_rendered_lines_with_file_reads_and_supports_fresh(repo):
    from src.agents.read_ledger import ReadLedger
    from src.agents.utils import begin_tool_exchange
    from src.tools import dispatch
    from src.tools.tool_contracts import validate_tool_call

    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    window = begin_tool_exchange(history, "batch")
    symbol = read_symbol("alpha")
    ledger.append("read_symbol", symbol, window)
    args = {"file_path": "pkg/a.py", "offset": 2, "limit": 1}
    repeat = ledger.append("read_file", dispatch("read_file", args), window)
    assert repeat["unchanged"] and repeat["visible_lines"] == 1
    args = {"name": "alpha", "fresh": True}
    assert validate_tool_call("read_symbol", args) is None
    forced = ledger.append("read_symbol", dispatch("read_symbol", args), window)
    assert forced["new_lines"] == 2 and forced["visible_lines"] == 0
    assert "return x + 1" in window[-1].blocks[-1]
