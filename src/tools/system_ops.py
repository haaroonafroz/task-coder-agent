"""
System operation tools — run_pytest, run_linter, install_dependency,
search_grep, run_shellscript.

All subprocess invocations route through the sandbox executor (Phase 9):
command policy, session jail, scrubbed env, process groups, optional bwrap.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

from src.settings import get_settings
from src.sandbox.commands import canonicalize_shell_script
from src.sandbox.context import get_sandbox_context
from src.sandbox.env import resolve_python
from src.sandbox.executor import get_executor
from src.sandbox.policy import NetworkMode, ShellProfile
from src.tools.file_ops import _SKIP_TREE_DIRS
from src.tools.paths import (
    get_workspace_root,
    is_sensitive_workspace_path,
    normalize_shell_command,
    normalize_workspace_path,
    resolve_workspace_path,
)


def _executor():
    return get_executor()


def _run_argv(
    cmd: list[str],
    cwd: Path,
    timeout: int,
    *,
    profile: ShellProfile = "worker",
    network: NetworkMode = NetworkMode.NONE,
    use_venv: bool = True,
) -> dict[str, Any]:
    """Execute argv via sandbox executor."""
    result = _executor().run_argv(
        cmd,
        timeout=timeout,
        network=network,
        profile=profile,
        cwd=cwd,
        use_venv=use_venv,
    )
    return result


# ---------------------------------------------------------------------------
# run_pytest
# ---------------------------------------------------------------------------

def run_pytest(test_path: str, extra_args: str = "-v --tb=short") -> dict[str, Any]:
    """
    Run pytest on a target file or directory.

    Args:
        test_path:  Path relative to workspace/ (e.g. tests/test_email.py).
        extra_args: Additional pytest CLI flags as a space-separated string.

    Returns:
        {"passed": bool, "returncode": int, "stdout": str, "stderr": str, "cwd": str}
    """
    try:
        target = resolve_workspace_path(test_path)
    except ValueError as exc:
        return {"passed": False, "returncode": -1, "stdout": "", "stderr": str(exc)}

    rel = target.relative_to(get_workspace_root().resolve())
    extra = extra_args.split() if extra_args else []
    ctx = get_sandbox_context()
    python = resolve_python(ctx) if ctx else sys.executable
    cmd = [python, "-m", "pytest", str(rel)] + extra
    result = _run_argv(cmd, cwd=get_workspace_root(), timeout=120)
    result["passed"] = result["returncode"] == 0
    result["test_path"] = str(rel)
    return result


# ---------------------------------------------------------------------------
# run_linter
# ---------------------------------------------------------------------------

def run_linter(
    target_path: str,
    tool: str = "flake8",
    extra_args: str = "--max-line-length=120",
) -> dict[str, Any]:
    """
    Run flake8 or black --check on a target file or directory.

    Args:
        target_path: Path relative to workspace/.
        tool:        "flake8" or "black".
        extra_args:  Additional linter flags.

    Returns:
        {"clean": bool, "returncode": int, "stdout": str, "stderr": str, "cwd": str}
    """
    try:
        target = resolve_workspace_path(target_path)
    except ValueError as exc:
        return {"clean": False, "returncode": -1, "stdout": "", "stderr": str(exc)}

    rel = target.relative_to(get_workspace_root().resolve())
    extra = extra_args.split() if extra_args else []
    ctx = get_sandbox_context()
    python = resolve_python(ctx) if ctx else sys.executable

    if tool == "black":
        cmd = [python, "-m", "black", "--check", str(rel)] + extra
    else:
        cmd = [python, "-m", "flake8", str(rel)] + extra

    result = _run_argv(cmd, cwd=get_workspace_root(), timeout=60)
    result["clean"] = result["returncode"] == 0
    result["target_path"] = str(rel)
    return result


# ---------------------------------------------------------------------------
# install_dependency
# ---------------------------------------------------------------------------

def _resolve_install_python(ctx) -> tuple[str, str, str]:
    """Return ``(python, env_kind, note)`` for a dependency install.

    Managed sessions always use the harness session venv. Attached external
    projects resolve to their own venv (``.venv``/``venv`` reused, else
    created in place) so checks and installs share the project interpreter.
    When project-venv setup fails, fall back to the session venv and say so.
    """
    if ctx.workspace_kind == "external":
        try:
            return str(ctx.ensure_project_venv()), "project", ""
        except Exception as exc:
            fallback = str(ctx.ensure_venv())
            return (
                fallback,
                "session",
                f"project venv unavailable ({exc}); fell back to session venv",
            )
    return str(ctx.ensure_venv()), "session", ""


def _package_pip_show(python: str, base_name: str, ctx) -> bool:
    """True when pip already reports the package in the target env."""
    try:
        result = _executor().run_argv(
            [python, "-m", "pip", "show", base_name],
            ctx=ctx,
            timeout=30,
            profile="pip",
            cwd=ctx.workspace_root,
            use_venv=False,
        )
    except Exception:
        return False
    return bool(result.get("success", False))


def install_dependency(package_name: str) -> dict[str, Any]:
    """
    Install a Python package into the session venv, or into the attached
    external project's own venv (``.venv``/``venv`` — reused when present,
    created otherwise).

    Idempotent: returns success immediately when pip already reports the
    package in the target environment. Managed sessions always use the
    harness session venv; only harness-owned ``requirements.txt`` files are
    maintained (an external project's file is never modified).

    Args:
        package_name: Package name with optional version specifier (e.g. "httpx>=0.27.0").

    Returns:
        {"success": bool, "stdout": str, "stderr": str,
         "already_installed": bool, "environment": {"kind": "project"|"session", "python": str}}
    """
    ctx = get_sandbox_context()
    if ctx is None:
        return {"success": False, "stdout": "", "stderr": "No active sandbox context"}
    if ctx.workspace_mode == "read_only":
        return {
            "success": False,
            "stdout": "",
            "stderr": "Cannot install dependencies for a read-only workspace",
        }

    base_name = re.split(r"[><=!]", package_name)[0].strip()
    if not base_name:
        return {"success": False, "stdout": "", "stderr": f"Invalid package name: {package_name!r}"}

    try:
        python, env_kind, env_note = _resolve_install_python(ctx)
    except Exception as exc:
        return {"success": False, "stdout": "", "stderr": f"venv creation failed: {exc}"}

    environment = {"kind": env_kind, "python": python}
    if _package_pip_show(python, base_name, ctx):
        return {
            "success": True,
            "stdout": f"{base_name} already installed in {env_kind} environment",
            "stderr": "",
            "already_installed": True,
            "environment": environment,
        }

    cmd = [python, "-m", "pip", "install", package_name, "--quiet"]
    result = _executor().run_argv(
        cmd,
        ctx=ctx,
        timeout=180,
        network=NetworkMode.PIP_EGRESS,
        profile="pip",
        cwd=ctx.workspace_root,
        use_venv=True,
    )
    result["already_installed"] = False
    result["environment"] = environment
    if env_note:
        result["note"] = env_note

    # Only harness-owned requirements files are maintained — never rewrite
    # a user's project manifest as a side effect of an install.
    if result["success"] and env_kind == "session":
        req_file = get_workspace_root() / "requirements.txt"
        if req_file.exists():
            existing = req_file.read_text(encoding="utf-8")
            if base_name not in existing:
                req_file.write_text(existing.rstrip() + f"\n{package_name}\n", encoding="utf-8")

    return result


# ---------------------------------------------------------------------------
# uninstall_dependency
# ---------------------------------------------------------------------------

def uninstall_dependency(package_name: str) -> dict[str, Any]:
    """
    Uninstall a Python package from the selected project or harness environment.

    Args:
        package_name: Package name with optional version specifier.

    Returns:
        {"success": bool, "stdout": str, "stderr": str}
    """
    ctx = get_sandbox_context()
    if ctx is None:
        return {"success": False, "stdout": "", "stderr": "No active sandbox context"}
    if ctx.workspace_mode == "read_only":
        return {
            "success": False,
            "stdout": "",
            "stderr": "Cannot uninstall dependencies for a read-only workspace",
        }

    if not ctx.venv_python.exists():
        return {"success": False, "stdout": "", "stderr": "Session venv not initialized"}

    python = str(ctx.venv_python)
    cmd = [python, "-m", "pip", "uninstall", package_name, "-y", "--quiet"]
    result = _executor().run_argv(
        cmd,
        ctx=ctx,
        timeout=180,
        network=NetworkMode.PIP_EGRESS,
        profile="pip",
        cwd=ctx.workspace_root,
    )

    req_file = get_workspace_root() / "requirements.txt"
    if result["success"] and req_file.exists():
        existing = req_file.read_text(encoding="utf-8")
        base_name = re.split(r"[><=!]", package_name)[0].strip()
        lines = existing.splitlines()
        new_lines = []
        for line in lines:
            clean_line = line.strip()
            if not clean_line or clean_line.startswith("#"):
                new_lines.append(line)
                continue
            if re.split(r"[><=!]", clean_line)[0].strip() == base_name:
                continue
            new_lines.append(line)
        req_file.write_text("\n".join(new_lines).rstrip() + "\n", encoding="utf-8")

    return result


# ---------------------------------------------------------------------------
# search_grep
# ---------------------------------------------------------------------------

_GREP_MAX_ROWS_PER_FILE = 50  # rg --max-count is per file; totals are capped below
_GREP_MAX_COLUMNS = 500  # longer lines are dropped by rg before they reach the model
_GREP_LEGACY_MAX_RESULTS = 200  # default used when text_tool_results is off


def _grep_relpath(raw: str, ws_root: Path, cache: dict[str, Optional[str]]) -> Optional[str]:
    """Workspace-relative path for a search hit, or None when it must be hidden."""
    if raw in cache:
        return cache[raw]
    rel: Optional[str] = None
    abs_file = ws_root / raw
    if not is_sensitive_workspace_path(abs_file):
        try:
            rel = str(abs_file.resolve().relative_to(ws_root))
        except ValueError:
            rel = None
    cache[raw] = rel
    return rel


def _grep_from_rg(
    stdout: str,
    ws_root: Path,
    *,
    cap: int,
    context: int,
    files_only: bool,
) -> dict[str, Any]:
    """Parse ``rg --json`` (or ``--count-matches``) output into the tool result shape."""
    cache: dict[str, Optional[str]] = {}
    matches: list[dict[str, str]] = []
    context_lines: dict[str, dict[str, str]] = {}
    files_with_match: set[str] = set()
    matched_lines = 0
    summary: Optional[dict[str, Any]] = None
    files: list[dict[str, Any]] = []

    for line in stdout.splitlines():
        if files_only:
            raw, sep, count_text = line.rpartition(":")
            if not sep or not count_text.strip().isdigit():
                continue
            rel = _grep_relpath(raw, ws_root, cache)
            if rel is not None:
                files.append({"file": rel, "count": int(count_text)})
            continue

        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        data = event.get("data") or {}
        if kind == "summary":
            summary = data.get("stats") or {}
            continue
        if kind not in ("match", "context"):
            continue
        raw = (data.get("path") or {}).get("text")
        text = (data.get("lines") or {}).get("text")
        number = data.get("line_number")
        if raw is None or text is None or number is None:
            continue
        rel = _grep_relpath(str(raw), ws_root, cache)
        if rel is None:
            continue
        text = str(text).rstrip("\n")
        if kind == "match":
            matched_lines += 1
            files_with_match.add(rel)
            if len(matches) < cap:
                matches.append({"file": rel, "line_no": str(number), "text": text})
        elif context:
            context_lines.setdefault(rel, {})[str(number)] = text

    if files_only:
        total_matches = sum(item["count"] for item in files)
        total_files = len(files)
        shown = files[:cap]
        return {
            "success": True,
            "matches": [],
            "files": shown,
            "match_count": len(shown),
            "total_matches": total_matches,
            "total_files": total_files,
            "truncated": total_files > len(shown),
        }

    total_matches = int((summary or {}).get("matched_lines", matched_lines) or matched_lines)
    total_files = int((summary or {}).get("searches_with_match", len(files_with_match)) or len(files_with_match))
    result: dict[str, Any] = {
        "success": True,
        "matches": matches,
        "match_count": len(matches),
        "total_matches": total_matches,
        "total_files": total_files,
        "truncated": total_matches > len(matches),
    }
    if context:
        shown_files = {m["file"] for m in matches}
        result["context_lines"] = {f: lines for f, lines in context_lines.items() if f in shown_files}
    return result


def _iter_search_files(target: Path, ws_root: Path, glob: Optional[str]):
    """Yield (absolute path, workspace-relative path) for searchable files under target."""
    import os
    from fnmatch import fnmatch

    for dirpath, dirnames, filenames in os.walk(target):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_TREE_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if is_sensitive_workspace_path(path) or not path.is_file():
                continue
            try:
                rel = str(path.resolve().relative_to(ws_root))
            except ValueError:
                continue
            if glob and not (fnmatch(name, glob) or fnmatch(rel, glob)):
                continue
            yield path, rel


def _grep_python(
    query: str,
    target: Path,
    ws_root: Path,
    *,
    cap: int,
    context: int,
    files_only: bool,
    glob: Optional[str],
    ignore_case: bool,
) -> dict[str, Any]:
    try:
        pattern = re.compile(query, re.IGNORECASE if ignore_case else 0)
    except re.error as exc:
        return {"success": False, "matches": [], "match_count": 0, "error": f"Invalid regex: {exc}"}

    matches: list[dict[str, str]] = []
    context_lines: dict[str, dict[str, str]] = {}
    files: list[dict[str, Any]] = []
    total_matches = 0
    total_files = 0
    for path, rel in _iter_search_files(target, ws_root, glob):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        hits = [idx for idx, text in enumerate(lines) if pattern.search(text)]
        if not hits:
            continue
        total_files += 1
        total_matches += len(hits)
        if files_only:
            files.append({"file": rel, "count": len(hits)})
            continue
        for idx in hits:
            if len(matches) < cap:
                matches.append({"file": rel, "line_no": str(idx + 1), "text": lines[idx]})
        if context:
            hit_set = set(hits)
            numbered = context_lines.setdefault(rel, {})
            for idx in hits:
                for j in range(max(0, idx - context), min(len(lines), idx + context + 1)):
                    if j not in hit_set:
                        numbered[str(j + 1)] = lines[j]

    if files_only:
        shown = files[:cap]
        return {
            "success": True,
            "matches": [],
            "files": shown,
            "match_count": len(shown),
            "total_matches": total_matches,
            "total_files": total_files,
            "truncated": total_files > len(shown),
        }
    result: dict[str, Any] = {
        "success": True,
        "matches": matches,
        "match_count": len(matches),
        "total_matches": total_matches,
        "total_files": total_files,
        "truncated": total_matches > len(matches),
    }
    if context:
        shown_files = {m["file"] for m in matches}
        result["context_lines"] = {f: lines for f, lines in context_lines.items() if f in shown_files}
    return result


def search_grep(
    query: str,
    target_dir: str = ".",
    max_results: Optional[int] = None,
    context: int = 0,
    files_only: bool = False,
    glob: Optional[str] = None,
    ignore_case: bool = False,
) -> dict[str, Any]:
    """
    Regex search under target_dir (ripgrep, with a Python fallback).

    Args:
        query:       Regex pattern. A leading "-" is treated as part of the pattern.
        target_dir:  Directory relative to workspace/ (default: workspace root).
        max_results: Cap on returned matches (or files with files_only). Defaults to
                     runtime.context.grep_default_max_results.
        context:     Lines of context around each match, 0-3.
        files_only:  Return per-file match counts instead of matching lines.
        glob:        Only search files whose name or relative path matches, e.g. "*.py".
        ignore_case: Case-insensitive matching.

    Returns:
        {"success": True, "matches": [{"file", "line_no", "text"}], "match_count": int,
         "total_matches": int, "total_files": int, "truncated": bool, "query": str, "cwd": str}
        plus "context_lines" when context > 0, and "files" when files_only.
        {"success": False, "matches": [], "match_count": 0, "error": "<message>"}
    """
    ctx = get_settings().runtime.context
    if max_results is None:
        cap = _GREP_LEGACY_MAX_RESULTS if not ctx.text_tool_results else ctx.grep_default_max_results
    else:
        cap = max_results
    cap = min(500, max(1, int(cap)))
    context = min(3, max(0, int(context or 0)))

    try:
        target = resolve_workspace_path(target_dir or ".")
    except ValueError as exc:
        return {"success": False, "matches": [], "match_count": 0, "error": str(exc), "query": query}

    if is_sensitive_workspace_path(target):
        return {
            "success": False,
            "matches": [],
            "match_count": 0,
            "error": "SENSITIVE FILE DENIED: this path is not agent-accessible.",
            "query": query,
        }
    if not target.exists():
        return {
            "success": False,
            "matches": [],
            "match_count": 0,
            "error": f"Directory not found: {normalize_workspace_path(target_dir)}",
            "query": query,
        }

    ws_root = get_workspace_root().resolve()
    argv = ["rg", "--no-messages"]
    if files_only:
        argv += ["--count-matches", "--with-filename"]
    else:
        argv += [
            "--json",
            "--max-count", str(_GREP_MAX_ROWS_PER_FILE),
            "--max-columns", str(_GREP_MAX_COLUMNS),
        ]
        if context:
            argv += ["-C", str(context)]
    if ignore_case:
        argv.append("--ignore-case")
    if glob:
        argv += ["--glob", str(glob)]
    argv += ["--", query, str(target.relative_to(ws_root))]

    rg_result = _run_argv(argv, cwd=ws_root, timeout=30)
    if rg_result["returncode"] in (0, 1):
        result = _grep_from_rg(
            rg_result.get("stdout", "") or "",
            ws_root,
            cap=cap,
            context=context,
            files_only=files_only,
        )
    else:
        result = _grep_python(
            query,
            target,
            ws_root,
            cap=cap,
            context=context,
            files_only=files_only,
            glob=glob,
            ignore_case=ignore_case,
        )
    result.setdefault("query", query)
    result["cwd"] = str(ws_root)
    return result


# ---------------------------------------------------------------------------
# run_shellscript
# ---------------------------------------------------------------------------

def run_shellscript(
    script: str,
    timeout: int = 30,
    profile: ShellProfile = "worker",
) -> dict[str, Any]:
    """
    Execute a shell script inside the session sandbox.

    The script is validated against the command policy for the given profile
    before execution.  ``validation`` profile is stricter (validator contracts).

    Args:
        script:   Shell command or multi-line bash script.
        timeout:  Wall-clock timeout in seconds.
        profile:  Policy profile — ``worker`` | ``validation`` | ``pip``.

    Returns:
        {"success": bool, "stdout": str, "stderr": str, "returncode": int, "timed_out": bool}
    """
    script = normalize_shell_command(script)
    ctx = get_sandbox_context()
    if ctx is not None:
        script = canonicalize_shell_script(script, ctx=ctx)
        # Read-only bindings cannot run mutating shells. Force the read-only
        # review profile so writes/installs are policy-denied, not executed.
        if ctx.workspace_mode == "read_only" and profile == "worker":
            profile = "review"
    return _executor().run_shell(script, timeout=timeout, profile=profile)
