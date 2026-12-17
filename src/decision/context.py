"""Compact, fixed-order context for each decision point.

Builders take plain values from the caller (no harness imports), so this module
can be tested without a running mission. ``render_state`` produces the text
sent as the decision ``input``; every field is truncated so prompt size stays
bounded and predictable.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Optional

MAX_INPUT_CHARS = 6000
_FIELD_CHARS = 1200

_ERROR_CLASSES = {
    "assertion": re.compile(r"AssertionError|assert\s"),
    "import": re.compile(r"ImportError|ModuleNotFoundError|No module named"),
    "syntax": re.compile(r"SyntaxError|IndentationError"),
    "runtime": re.compile(r"NameError|AttributeError|TypeError|KeyError|ValueError"),
    "no_tests_collected": re.compile(r"collected 0 items|no tests ran"),
}
_PATH_RE = re.compile(r"[\w./-]+\.(?:py|ts|tsx|js|jsx|md|json|yaml|yml|toml|html|css)\b")


def _text(value: Any, limit: int = _FIELD_CHARS) -> str:
    if value is None:
        return "(none)"
    if isinstance(value, (list, tuple)):
        items = [str(item)[:200] for item in list(value)[:12]]
        return "; ".join(items) if items else "(none)"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)[:limit]
    return str(value)[:limit] or "(none)"


def render_state(state: dict[str, Any]) -> str:
    """Render a state dict as ``key: value`` lines, in insertion order."""
    lines = [f"{key}: {_text(value)}" for key, value in state.items()]
    return "\n".join(lines)[:MAX_INPUT_CHARS]


def diff_stats(diff_text: str) -> dict[str, Any]:
    files = 0
    added = removed = 0
    for line in (diff_text or "").splitlines():
        if line.startswith("diff --git"):
            files += 1
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return {"files": files, "added": added, "removed": removed}


def error_classes(output: str, returncode: Optional[int]) -> dict[str, bool]:
    found = {name: bool(pattern.search(output or "")) for name, pattern in _ERROR_CLASSES.items()}
    found["command_not_found"] = returncode == 127
    return found


def _tail(text: str, lines: int = 25, chars: int = 1200) -> str:
    kept = "\n".join((text or "").splitlines()[-lines:])
    return kept[-chars:]


def route_state(
    *,
    request: str,
    run_kind: str,
    workspace_has_files: bool,
    previous_plan_summary: str,
) -> dict[str, Any]:
    return {
        "request": request[:1200],
        "run_kind": run_kind,
        "workspace_has_files": workspace_has_files,
        "has_traceback": "Traceback (most recent call last)" in request,
        "mentioned_source_paths": len(set(_PATH_RE.findall(request))),
        "previous_plan": previous_plan_summary,
        "request_words": len(request.split()),
    }


def explore_state(
    *,
    run_kind: str,
    has_meaningful_code: bool,
    triage_route: str,
    triage_confidence: str,
    candidate_file_count: int,
    has_escalation_brief: bool,
    completed_milestones: int,
    total_milestones: int,
    request: str,
) -> dict[str, Any]:
    return {
        "run_kind": run_kind,
        "has_meaningful_code": has_meaningful_code,
        "triage_route": triage_route,
        "triage_confidence": triage_confidence,
        "candidate_file_count": candidate_file_count,
        "has_escalation_brief": has_escalation_brief,
        "milestones_completed": f"{completed_milestones}/{total_milestones}",
        "request": request[:800],
    }


def validator_state(
    *,
    milestone_id: str,
    title: str,
    contract_type: str,
    command: str,
    returncode: Optional[int],
    retry: int,
    max_retries: int,
    output: str,
    diff_text: str,
    out_of_scope_files: Iterable[str] = (),
) -> dict[str, Any]:
    return {
        "milestone": f"{milestone_id} {title}",
        "contract_type": contract_type,
        "command": command,
        "returncode": returncode,
        "retry": f"{retry + 1}/{max_retries}",
        "error_classes": {k: v for k, v in error_classes(output, returncode).items() if v},
        "output_tail": _tail(output),
        "diff": diff_stats(diff_text),
        "out_of_scope_files": list(out_of_scope_files),
    }


def fix_verify_state(
    *,
    criteria: list[str],
    target_files: list[str],
    files_modified: list[str],
    checks: list[dict[str, Any]],
    diff_text: str,
) -> dict[str, Any]:
    failed = [c for c in checks if not c.get("success")]
    return {
        "fix_criteria": [str(c)[:200] for c in criteria[:6]],
        "target_files": target_files,
        "files_modified": files_modified,
        "deterministic_checks": [
            {
                "check": c.get("check", ""),
                "success": bool(c.get("success")),
                "stderr_head": str(c.get("stderr", "")).strip().splitlines()[:1],
            }
            for c in checks[:8]
        ],
        "deterministic_failures": len(failed),
        "diff": diff_stats(diff_text),
    }


def escalation_state(
    *,
    origin: str,
    verdict: str,
    retry_count: int,
    files_modified: list[str],
    target_files: list[str],
    sensitive_paths_touched: bool,
    error_tail: list[str],
    infra_gap: bool,
    finding_severities: dict[str, int],
    verification_verdict: str,
) -> dict[str, Any]:
    return {
        "origin": origin,
        "handoff_verdict": verdict,
        "retry_count": retry_count,
        "files_modified": files_modified,
        "target_files": target_files,
        "sensitive_paths_touched": sensitive_paths_touched,
        "error_tail": [str(line)[:300] for line in error_tail[-4:]],
        "missing_toolchain_suspected": infra_gap,
        "review_findings_by_severity": finding_severities,
        "verification_verdict": verification_verdict,
    }


def retry_state(
    *,
    retry_number: int,
    max_retries: int,
    error_summary: str,
    files_modified: int,
    tool_calls: int,
    returncode: Optional[int],
    previous_returncode: Optional[int],
) -> dict[str, Any]:
    return {
        "attempt": f"{retry_number}/{max_retries}",
        "failure": error_summary[:1200],
        "files_modified_so_far": files_modified,
        "worker_tool_calls": tool_calls,
        "returncode": returncode,
        "previous_returncode": previous_returncode,
    }


def blocked_state(
    *,
    reason: str,
    clarification: str,
    target_files: list[str],
    tool_calls: int,
    breaker_fired: bool,
) -> dict[str, Any]:
    return {
        "worker_reason": reason[:600],
        "worker_clarification": clarification[:600],
        "target_files": target_files,
        "worker_tool_calls": tool_calls,
        "tool_failure_breaker_fired": breaker_fired,
    }
