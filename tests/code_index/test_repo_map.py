"""Ranked repo map: focus, ranking, budget, empty graphs, and prompt integration gating."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents import orchestrator_explore
from src.code_index import sync
from src.code_index.repo_map import build_repo_map, repo_map_for_workspace
from src.code_index.sync import ensure_index
from src.settings import get_settings
from src.tools import code_nav
from src.tools.paths import reset_workspace_root, set_workspace_root


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(get_settings().runtime.context, "code_index_min_source_files", 1)
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "hub.py").write_text(
        "def helper_fn(x):\n    return x\n\n\ndef other_helper(y):\n    return y\n",
        encoding="utf-8",
    )
    for idx in range(1, 4):
        (root / "pkg" / f"user{idx}.py").write_text(
            f"from pkg.hub import helper_fn\n\n\ndef use{idx}():\n    return helper_fn({idx})\n",
            encoding="utf-8",
        )
    (root / "pkg" / "isolated.py").write_text("def lonely_fn():\n    return 0\n", encoding="utf-8")
    set_workspace_root(root)
    sync._count_cache.clear()
    code_nav._last_sync.clear()
    ensure_index(root)  # build_repo_map reads the index without syncing
    try:
        yield root
    finally:
        reset_workspace_root()


def _file_order(text: str) -> list[str]:
    return [line for line in text.splitlines() if line and not line.startswith(" ")]


def test_referenced_file_outranks_isolated_file(repo: Path) -> None:
    result = repo_map_for_workspace(repo, focus_files=[], focus_names=[], budget_tokens=1000)
    assert result is not None
    order = _file_order(result.text)
    assert order.index("pkg/hub.py") < order.index("pkg/isolated.py")


def test_focus_files_come_first(repo: Path) -> None:
    text = build_repo_map(repo, focus_files=["pkg/isolated.py"], focus_names=[], budget_tokens=1000)
    assert _file_order(text)[0] == "pkg/isolated.py"


def test_focus_names_pull_defining_file_forward(repo: Path) -> None:
    text = build_repo_map(repo, focus_files=[], focus_names=["lonely_fn"], budget_tokens=1000)
    assert _file_order(text)[0] == "pkg/isolated.py"


def test_budget_is_respected_and_blocks_stay_whole(repo: Path) -> None:
    small = build_repo_map(repo, focus_files=[], focus_names=[], budget_tokens=40)
    assert len(small) <= 40 * 4
    lines = [line for line in small.split("\n") if line]
    assert lines and not lines[0].startswith(" ")
    for line in lines:
        assert line.startswith("  L") or not line.startswith(" ")  # symbol rows are indented
    big = build_repo_map(repo, focus_files=[], focus_names=[], budget_tokens=1000)
    assert len(big) > len(small)
    assert len(big) <= 1000 * 4


def test_empty_graph_does_not_crash(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(get_settings().runtime.context, "code_index_min_source_files", 1)
    root = tmp_path / "solo"
    root.mkdir()
    (root / "only.py").write_text("x = 1\n", encoding="utf-8")
    sync._count_cache.clear()
    result = repo_map_for_workspace(root, focus_files=["missing.py"], focus_names=[], budget_tokens=500)
    assert result is not None
    assert "only.py" in result.text


def test_orientation_uses_legacy_tree_when_index_disabled(repo: Path, monkeypatch) -> None:
    monkeypatch.setattr(get_settings().runtime.context, "code_index_enabled", False)
    sync._count_cache.clear()
    calls: list[tuple[str, dict]] = []
    real = orchestrator_explore.dispatch

    def spy(name, args):
        calls.append((name, dict(args)))
        return real(name, args)

    monkeypatch.setattr(orchestrator_explore, "dispatch", spy)
    text = orchestrator_explore.build_workspace_orientation(repo, "fix helper_fn in pkg/hub.py")
    tree_calls = [args for name, args in calls if name == "list_directory"]
    assert tree_calls and tree_calls[0]["max_depth"] == 4
    assert "### Repo map" not in text


def test_orientation_adds_repo_map_when_index_on(repo: Path, monkeypatch) -> None:
    calls: list[tuple[str, dict]] = []
    real = orchestrator_explore.dispatch

    def spy(name, args):
        calls.append((name, dict(args)))
        return real(name, args)

    monkeypatch.setattr(orchestrator_explore, "dispatch", spy)
    text = orchestrator_explore.build_workspace_orientation(repo, "fix helper_fn in pkg/hub.py")
    tree_calls = [args for name, args in calls if name == "list_directory"]
    assert tree_calls and tree_calls[0]["max_depth"] == 2
    assert "### Repo map (ranked)" in text
    # Focus came from the request path, so hub.py is the first entry inside the map.
    first_entry = text.split("### Repo map (ranked)\n```\n", 1)[1].splitlines()[0]
    assert first_entry == "pkg/hub.py"


def test_repo_map_tool_clamps_budget(repo: Path) -> None:
    low = code_nav.repo_map(budget_tokens=1)
    high = code_nav.repo_map(budget_tokens=99999)
    assert low["budget_tokens"] == 200
    assert high["budget_tokens"] == 2000
    assert low["success"] and high["success"]
