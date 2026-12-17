"""Code navigation tools backed by the code index.

``file_outline``, ``find_symbol``, ``find_references`` and ``read_symbol`` answer
in tens of lines instead of whole files. Every tool first refreshes the index
(at most once every ``_FRESH_TTL`` seconds per workspace) and reports
"unavailable" when the workspace is too small or the index is disabled.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from src.code_index.store import IndexStore
from src.code_index.repo_map import repo_map_for_workspace
from src.code_index.sync import ensure_index, index_available, index_db_path
from src.tools.file_ops import read_file
from src.tools.paths import get_workspace_root, normalize_workspace_path

CODE_NAV_TOOLS = ("file_outline", "find_symbol", "find_references", "read_symbol", "repo_map")
_FRESH_TTL = 2.0
_OUTLINE_MAX = 150
_FIND_MAX = 20
_REF_TEXT_MAX = 160
_last_sync: dict[str, float] = {}

_UNAVAILABLE = {
    "success": False,
    "error": "Code index unavailable for this workspace; use search_grep/read_file.",
}


def _root() -> Path:
    return get_workspace_root().resolve()


def _ready(root: Path) -> Optional[IndexStore]:
    """Return a fresh store, or None when the index is not in use for this workspace."""
    if not index_available(root):
        return None
    key = str(root)
    now = time.monotonic()
    if now - _last_sync.get(key, float("-inf")) >= _FRESH_TTL:
        ensure_index(root)
        _last_sync[key] = now
    return IndexStore(index_db_path(root))


def _symbol_dict(sym) -> dict[str, Any]:
    return {
        "kind": sym.kind,
        "qualname": sym.qualname,
        "signature": sym.signature,
        "start_line": sym.start_line,
        "end_line": sym.end_line,
    }


def file_outline(file_path: str) -> dict[str, Any]:
    """Classes and functions in one file, with signatures and line ranges."""
    rel = normalize_workspace_path(file_path)
    if not rel.endswith(".py"):
        suffix = Path(rel).suffix or "(no suffix)"
        return {"success": False, "error": f"No outline for {suffix} files; use read_file."}
    root = _root()
    store = _ready(root)
    if store is None:
        return dict(_UNAVAILABLE)
    record = store.list_files().get(rel)
    if record is None:
        return {"success": False, "error": f"File not indexed: {rel}"}
    symbols = store.symbols_in_file(rel)
    return {
        "success": True,
        "path": rel,
        "total_lines": record.total_lines,
        "symbols": [_symbol_dict(s) for s in symbols[:_OUTLINE_MAX]],
        "truncated": len(symbols) > _OUTLINE_MAX,
    }


def find_symbol(name: str, kind: Optional[str] = None) -> dict[str, Any]:
    """Where a name is defined. Matches the bare name or a qualified ``Class.name``."""
    root = _root()
    store = _ready(root)
    if store is None:
        return dict(_UNAVAILABLE)
    found = store.locate(name, kind or None)
    matches = []
    for path, sym in found[:_FIND_MAX]:
        item = _symbol_dict(sym)
        item["path"] = path
        matches.append(item)
    return {"success": True, "name": name, "matches": matches, "total": len(found)}


def _module_of(rel: str) -> str:
    stem = rel[:-3] if rel.endswith(".py") else rel
    if stem.endswith("/__init__"):
        stem = stem[: -len("/__init__")]
    return stem.replace("/", ".")


def _imports_module(imports: list, module: str) -> bool:
    for imp in imports:
        target = imp.module.lstrip(".")
        if not target:
            continue
        if target == module or module.endswith("." + target) or target.endswith("." + module):
            return True
    return False


def find_references(name: str, max_results: int = 30) -> dict[str, Any]:
    """Call and import sites for ``name``. Files importing the defining module come first."""
    root = _root()
    store = _ready(root)
    if store is None:
        return dict(_UNAVAILABLE)
    sites = _defining_sites(store, name)
    def_modules = {_module_of(path) for path, _ in sites}
    def_lines = {(path, sym.start_line) for path, sym in sites}
    refs = [(path, ref) for path, ref in store.refs_named(name) if (path, ref.line) not in def_lines]

    importers: dict[str, bool] = {}

    def imports_def(path: str) -> bool:
        if path not in importers:
            imports = store.imports_of(path)
            importers[path] = any(_imports_module(imports, module) for module in def_modules)
        return importers[path]

    refs.sort(key=lambda item: (not imports_def(item[0]), item[0], item[1].line))
    cap = max(1, min(int(max_results), 100))
    cache: dict[str, list[str]] = {}
    out = []
    for path, ref in refs[:cap]:
        out.append({
            "path": path,
            "line": ref.line,
            "kind": ref.kind,
            "enclosing": ref.enclosing,
            "text": _line_text(root, path, ref.line, cache),
        })
    return {"success": True, "name": name, "total": len(refs), "refs": out, "definitions": len(sites)}


def _defining_sites(store: IndexStore, name: str) -> list[tuple[str, Any]]:
    return store.locate(name)


def _line_text(root: Path, rel: str, line: int, cache: dict[str, list[str]]) -> str:
    if rel not in cache:
        try:
            cache[rel] = (root / rel).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            cache[rel] = []
    lines = cache[rel]
    text = lines[line - 1].strip() if 0 < line <= len(lines) else ""
    return text if len(text) <= _REF_TEXT_MAX else text[: _REF_TEXT_MAX - 1] + "…"


def read_symbol(name: str, file_path: Optional[str] = None, fresh: bool = False) -> dict[str, Any]:
    """Body of one definition, read through ``read_file`` so budgets and paging apply."""
    root = _root()
    store = _ready(root)
    if store is None:
        return dict(_UNAVAILABLE)
    rel_filter = normalize_workspace_path(file_path) if file_path else None
    sites = [(path, sym) for path, sym in _defining_sites(store, name)
             if rel_filter is None or path == rel_filter]
    if not sites:
        scope = f" in {rel_filter}" if rel_filter else ""
        return {"success": False, "error": f"No definition found for '{name}'{scope}"}
    if len(sites) > 1:
        return {
            "success": False,
            "error": "ambiguous",
            "candidates": [{"path": path, "qualname": sym.qualname, "start_line": sym.start_line}
                           for path, sym in sites],
            "hint": "Call read_symbol again with file_path set to one of the candidates.",
        }
    path, sym = sites[0]
    result = read_file(path, offset=sym.start_line, limit=sym.end_line - sym.start_line + 1, fresh=fresh)
    if result.get("success"):
        result["symbol"] = sym.qualname
    return result


def repo_map(focus_files: Optional[list] = None, budget_tokens: int = 1000) -> dict[str, Any]:
    """Ranked file and symbol map of the workspace, personalised toward ``focus_files``."""
    root = _root()
    budget = max(200, min(int(budget_tokens), 2000))
    focus = [normalize_workspace_path(str(p)) for p in (focus_files or []) if str(p).strip()]
    result = repo_map_for_workspace(root, focus_files=focus, focus_names=[], budget_tokens=budget)
    if result is None:
        return dict(_UNAVAILABLE)
    return {"success": True, "map": result.text, "files": result.files, "budget_tokens": budget}


def code_nav_tools_md(root: Optional[Path] = None) -> str:
    """Prompt rows for the navigation tools, or "" when the index is not in use."""
    root = root or _root()
    if not index_available(root):
        return ""
    return (
        "\n| Tool | Purpose |\n|------|---------|\n"
        "| `file_outline` | Classes and functions in a Python file, with line ranges (`file_path`) |\n"
        "| `find_symbol` | Where a name is defined (`name`, optional `kind`) |\n"
        "| `find_references` | Call and import sites of a name (`name`, optional `max_results`) |\n"
        "| `read_symbol` | Body of one function or class (`name`, optional `file_path`, `fresh` to resend) |\n"
        "| `repo_map` | Ranked map of files and main symbols (optional `focus_files`, `budget_tokens`) |\n\n"
        "For large Python files, use `file_outline` then `read_symbol` instead of reading the whole file.\n"
    )


def active_nav_tools(root: Optional[Path] = None) -> frozenset[str]:
    """Navigation tools to expose for this workspace; empty when the index is not in use."""
    root = root or _root()
    return frozenset(CODE_NAV_TOOLS) if index_available(root) else frozenset()
