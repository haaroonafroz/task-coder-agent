"""Index build, incremental sync, deletion, and the write hook."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.code_index import sync
from src.code_index.store import IndexStore
from src.code_index.sync import ensure_index, index_db_path, list_source_files, reindex_file
from src.settings import get_settings
from src.tools.paths import reset_workspace_root, set_workspace_root


@pytest.fixture()
def repo(tmp_path: Path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("TASK_CODER_HOME", str(home))
    root = tmp_path / "proj"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (root / "pkg" / "b.py").write_text("from pkg.a import alpha\n\ndef beta():\n    return alpha()\n", encoding="utf-8")
    (root / ".venv" / "lib").mkdir(parents=True)
    (root / ".venv" / "lib" / "skip.py").write_text("def hidden(): pass\n", encoding="utf-8")
    (root / ".env.py").write_text("TOKEN = 'x'\n", encoding="utf-8")
    set_workspace_root(root)
    sync._count_cache.clear()
    try:
        yield root
    finally:
        reset_workspace_root()


def test_listing_skips_venv_and_sensitive_files(repo: Path) -> None:
    files = list_source_files(repo)
    assert files == ["pkg/a.py", "pkg/b.py"]


def test_build_then_warm_run_parses_nothing(repo: Path) -> None:
    first = ensure_index(repo)
    assert first["parsed"] == 2
    second = ensure_index(repo)
    assert second["parsed"] == 0
    assert second["unchanged"] == 2


def test_incremental_sync_reparses_only_changed_file(repo: Path) -> None:
    ensure_index(repo)
    b = repo / "pkg" / "b.py"
    st = b.stat()
    b.write_text("from pkg.a import alpha\n\ndef beta():\n    return alpha() + 1\n", encoding="utf-8")
    os.utime(b, (st.st_atime + 5, st.st_mtime + 5))
    stats = ensure_index(repo)
    assert stats["parsed"] == 1


def test_deleted_file_is_removed(repo: Path) -> None:
    ensure_index(repo)
    (repo / "pkg" / "b.py").unlink()
    stats = ensure_index(repo)
    assert stats["removed"] == 1
    store = IndexStore(index_db_path(repo))
    assert store.symbols_named("beta") == []
    assert "pkg/b.py" not in store.list_files()


def test_reindex_file_updates_symbols_after_write(repo: Path) -> None:
    ensure_index(repo)
    store = IndexStore(index_db_path(repo))
    assert store.symbols_named("gamma") == []
    (repo / "pkg" / "a.py").write_text("def gamma():\n    return 2\n", encoding="utf-8")
    reindex_file(repo, "pkg/a.py")
    names = {s.qualname for s in store.symbols_named("gamma")}
    assert names == {"gamma"}
    assert store.symbols_named("alpha") == []


def test_reindex_file_never_builds_a_missing_index(repo: Path) -> None:
    reindex_file(repo, "pkg/a.py")
    assert not index_db_path(repo).exists()


def test_index_lives_outside_workspace(repo: Path) -> None:
    ensure_index(repo)
    db = index_db_path(repo)
    assert repo not in db.parents


def test_availability_respects_threshold_and_switch(repo: Path, monkeypatch) -> None:
    context = get_settings().runtime.context
    monkeypatch.setattr(context, "code_index_min_source_files", 5)
    assert sync.index_available(repo) is False
    monkeypatch.setattr(context, "code_index_min_source_files", 2)
    sync._count_cache.clear()
    assert sync.index_available(repo) is True
    monkeypatch.setattr(context, "code_index_enabled", False)
    sync._count_cache.clear()
    assert sync.index_available(repo) is False


def test_write_tool_refreshes_index_when_present(repo: Path) -> None:
    from src.tools import dispatch

    ensure_index(repo)
    result = dispatch("write_file", {"file_path": "pkg/a.py", "content": "def delta():\n    pass\n"})
    assert result["success"] is True, result
    store = IndexStore(index_db_path(repo))
    assert {s.qualname for s in store.symbols_named("delta")} == {"delta"}
