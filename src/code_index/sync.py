"""Build and incrementally update the code index for a workspace."""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from src.code_index.models import ParseResult
from src.code_index.python_parser import parse_python
from src.code_index.store import IndexStore
from src.settings import get_settings
from src.settings.store import resolve_home

# Only Python is parsed for now; JS/TS would need tree-sitter (not installed).
SUPPORTED_SUFFIXES = (".py",)
MAX_FILE_BYTES = 1_000_000
_SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".venv", "venv", ".tox", "__pycache__", "node_modules",
    ".next", ".nuxt", "target", "dist", "build", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", ".ipynb_checkpoints", "wandb",
})
_COUNT_TTL_SECONDS = 60.0
_count_cache: dict[str, tuple[float, int]] = {}


def index_db_path(root: Path) -> Path:
    key = hashlib.sha1(str(root.resolve()).encode("utf-8")).hexdigest()[:12]
    return resolve_home() / "code_index" / f"{key}.db"


def _is_candidate(rel: str, root: Path) -> bool:
    if not rel.endswith(SUPPORTED_SUFFIXES):
        return False
    # Imported here: importing src.tools.paths loads src.tools, which imports code_nav, which imports this module.
    from src.tools.paths import is_sensitive_workspace_path

    path = root / rel
    if is_sensitive_workspace_path(path):
        return False
    try:
        return path.is_file() and path.stat().st_size <= MAX_FILE_BYTES
    except OSError:
        return False


def list_source_files(root: Path) -> list[str]:
    """Workspace-relative candidate files. Uses ``git ls-files`` inside a repo."""
    root = root.resolve()
    rels: Optional[list[str]] = None
    if (root / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "ls-files", "-co", "--exclude-standard"],
                cwd=str(root), capture_output=True, text=True, timeout=10, check=False,
            )
            if proc.returncode == 0:
                rels = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        except (OSError, subprocess.SubprocessError):
            rels = None
    if rels is None:
        rels = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for name in filenames:
                rel = os.path.relpath(os.path.join(dirpath, name), root)
                rels.append(rel.replace(os.sep, "/"))
    return sorted({rel for rel in rels if _is_candidate(rel, root)})


def index_available(root: Path) -> bool:
    """True when the index is enabled and the workspace has enough source files to benefit."""
    ctx = get_settings().runtime.context
    if not ctx.code_index_enabled:
        return False
    key = str(root.resolve())
    now = time.monotonic()
    cached = _count_cache.get(key)
    if cached is None or now - cached[0] > _COUNT_TTL_SECONDS:
        count = len(list_source_files(root))
        _count_cache[key] = (now, count)
    else:
        count = cached[1]
    return count >= ctx.code_index_min_source_files


def _parse_file(root: Path, rel: str) -> tuple[ParseResult, str, float, int]:
    data = (root / rel).read_bytes()
    stat = (root / rel).stat()
    sha1 = hashlib.sha1(data).hexdigest()
    parsed = parse_python(rel, data.decode("utf-8", errors="replace"))
    return parsed, sha1, stat.st_mtime, stat.st_size


def ensure_index(root: Path) -> dict[str, int | float | str]:
    """Bring the index up to date. Re-parses only files whose stat and content hash changed."""
    started = time.perf_counter()
    root = root.resolve()
    store = IndexStore(index_db_path(root))
    current = list_source_files(root)
    known = store.list_files()
    parsed_count = unchanged = 0
    for rel in current:
        stat = (root / rel).stat()
        prior = known.get(rel)
        if prior and prior.mtime == stat.st_mtime and prior.size == stat.st_size:
            unchanged += 1
            continue
        parsed, sha1, mtime, size = _parse_file(root, rel)
        if prior and prior.sha1 == sha1:
            store.touch_file(rel, mtime=mtime, size=size)
            unchanged += 1
            continue
        store.replace_file(parsed, sha1=sha1, mtime=mtime, size=size)
        parsed_count += 1
    removed = 0
    gone = set(known) - set(current)
    for rel in gone:
        store.delete_file(rel)
        removed += 1
    _count_cache.pop(str(root), None)
    return {
        "files": len(current),
        "parsed": parsed_count,
        "unchanged": unchanged,
        "removed": removed,
        "ms": round((time.perf_counter() - started) * 1000.0, 1),
        "version": store.version(),
    }


def reindex_file(root: Path, rel: str) -> None:
    """Re-parse one file after a write. Only runs when the index already exists."""
    root = root.resolve()
    db = index_db_path(root)
    if not db.exists():
        return
    store = IndexStore(db)
    rel = rel.replace(os.sep, "/")
    if not _is_candidate(rel, root):
        if rel in store.list_files():
            store.delete_file(rel)
        return
    parsed, sha1, mtime, size = _parse_file(root, rel)
    store.replace_file(parsed, sha1=sha1, mtime=mtime, size=size)
