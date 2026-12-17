"""Read-only workspace exploration for the Orchestrator before plan emission."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

from src.agents.tool_diagnostics import compact_event_args, event_diagnostics
from src.agents.read_ledger import ReadLedger
from src.agents.tool_feedback import render_tool_feedback
from src.agents.utils import parse_agent_turn, validate_plan_payload, trim_conversation
from src.events import EventEmitter
from src.llm_client import ModelChoice, call_llm, span_model_name
from src.settings import get_settings
from src.telemetry import span_llm_call, span_tool_call, TelemetryContext
from src.tools import dispatch
from src.tools.tool_contracts import normalize_tool_args, validate_tool_call
from src.agents.llm_stream_events import stream_context_for
from src.code_index.repo_map import repo_map_for_workspace
from src.code_index.sync import index_available
from src.tools.code_nav import active_nav_tools, code_nav_tools_md

_ORCHESTRATOR_READ_TOOLS = frozenset({
    "list_directory",
    "read_file",
    "search_grep",
    "project_info",
    "git_diff",
    "view_git_log",
})

_TEXT_SUFFIXES = {
    ".c", ".css", ".csv", ".go", ".html", ".ini", ".java", ".js", ".json",
    ".jsx", ".md", ".py", ".rs", ".sh", ".sql", ".toml", ".ts", ".tsx",
    ".txt", ".xml", ".yaml", ".yml",
}
_SKIP_DIRS = {".git", ".pytest_cache", ".venv", "__pycache__", "node_modules", "target"}

MAX_ORCHESTRATOR_BATCH_CALLS = 3
_NON_JSON_RETRIES = 2

_FILE_PATH_RE = re.compile(
    r"""['"`]?([\w./-]+\.(?:html|htm|py|js|jsx|ts|tsx|json|md|css|yaml|yml|toml|xml|vue))['"`]?""",
    re.IGNORECASE,
)
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_QUOTED_RE = re.compile(r"""['"]([^'"]{3,80})['"]""")
_PORT_RE = re.compile(r"\b(?:localhost|127\.0\.0\.1):\d{2,5}\b")
_URL_RE = re.compile(r"https?://[^\s'\"<>]+")

_EXPLORE_TOOLS_MD = """\
## Read-only exploration tools

You may call these tools to orient yourself before emitting the plan.
You must NOT modify files — planning only.

| Tool | Purpose |
|------|---------|
| `search_grep` | Find symbols, strings, URLs — **use this first**. `files_only` lists matching files with counts; `context` (0–3) adds surrounding lines |
| `read_file` | Read a slice (`offset`, `limit` lines) after grep narrows the target |
| `list_directory` | Directory tree |
| `project_info` | Ecosystem manifests and bounded file list |
| `git_diff` | Recent uncommitted changes |
| `view_git_log` | Recent commits (`limit` ≤ 5) |

Rules:
- **grep before read** — never read a whole large file without grep first.
- Use `files_only` to find where something lives, then `read_file` with `offset`/`limit` on that file.
- `read_file` must use `offset` and `limit` unless the file is tiny (<80 lines).
- `target_files` in the final plan must be files you found via these tools.
- Acceptance criteria describe observable behavior, not line numbers.

Emit ONE JSON object per turn — either a tool call or the final plan:

```json
{"tool": "search_grep", "args": {"query": "8080"}, "reasoning": "Locate endpoint config."}
```

When ready, emit the plan:

```json
{"action": "plan", "plan": { ... full plan object ... }}
```
"""


def should_explore(
    run_kind: str,
    workspace_root: Optional[Path],
    *,
    enabled: Optional[bool] = None,
) -> tuple[bool, str]:
    """Return (explore, mode) where mode is ``full``, ``light``, or ``none``."""
    if enabled is None:
        enabled = get_settings().runtime.orchestrator_explore_enabled
    if not enabled or workspace_root is None or not workspace_root.exists():
        return False, "none"
    if run_kind == "repair":
        return True, "full"
    if run_kind == "new" and _workspace_has_meaningful_code(workspace_root):
        return True, "full"
    if run_kind == "resume" and _workspace_has_meaningful_code(workspace_root):
        return True, "light"
    return False, "none"


def explore_budget(mode: str) -> int:
    rt = get_settings().runtime
    if mode == "light":
        return rt.max_orchestrator_explore_light
    if mode == "full":
        return rt.max_orchestrator_explore_calls
    return 0


def build_workspace_orientation(
    workspace_root: Path,
    user_request: str,
    previous_plan: Optional[dict[str, Any]] = None,
    *,
    max_grep_patterns: int = 6,
    max_matches_per_pattern: int = 8,
) -> str:
    """Deterministic preflight: tree, project info, repo map, and grep hits (no full files)."""
    sections: list[str] = ["## Session orientation (harness preflight)\n"]

    project = dispatch("project_info", {"max_entries": 80})
    if project.get("success"):
        sections.append(
            "### Project\n"
            f"- ecosystems: {', '.join(project.get('ecosystems') or []) or '(none)'}\n"
            f"- manifests: {', '.join(project.get('manifests') or []) or '(none)'}\n"
        )

    # Grep runs first: its hits focus the repo map. Sections are appended in the original order below.
    patterns = _grep_patterns_from_request(user_request, previous_plan)[:max_grep_patterns]
    grep_sections: list[str] = []
    grep_files: list[str] = []
    if patterns:
        grep_sections.append("### Grep preflight\n")
        for pattern in patterns:
            result = dispatch("search_grep", {"query": pattern, "target_dir": "."})
            if not result.get("success"):
                continue
            matches = result.get("matches") or []
            if not matches:
                grep_sections.append(f"- `{pattern}` → no matches\n")
                continue
            grep_files.extend(str(match.get("file", "")) for match in matches)
            lines = []
            for match in matches[:max_matches_per_pattern]:
                lines.append(
                    f"  {match.get('file')}:{match.get('line_no')}: "
                    f"{str(match.get('text', '')).strip()[:120]}"
                )
            extra = int(result.get("total_matches", len(matches))) - max_matches_per_pattern
            suffix = f"  … +{extra} more\n" if extra > 0 else ""
            grep_sections.append(f"- `{pattern}`\n" + "\n".join(lines) + "\n" + suffix)

    index_on = index_available(workspace_root)
    tree = dispatch("list_directory", {"target_dir": ".", "max_depth": 2 if index_on else 4})
    if tree.get("success"):
        tree_cap = 1500 if index_on else 4000
        tree_text = str(tree.get("tree", ""))[:tree_cap]
        sections.append(f"### Directory tree\n```\n{tree_text}\n```\n")

    if index_on:
        repo_md = _repo_map_section(workspace_root, user_request, previous_plan, patterns, grep_files)
        if repo_md:
            sections.append(repo_md)

    if previous_plan:
        completed = [
            m.get("id", "?")
            for m in previous_plan.get("milestones", [])
            if m.get("status") == "completed"
        ]
        if completed:
            sections.append(
                "### Previous plan milestones (completed)\n"
                + ", ".join(completed)
                + "\n"
            )

    sections.extend(grep_sections)
    return "\n".join(sections)


def _repo_map_section(
    workspace_root: Path,
    user_request: str,
    previous_plan: Optional[dict[str, Any]],
    patterns: list[str],
    grep_files: list[str],
) -> str:
    """Ranked repo map focused on grep hits, planned files, and paths named in the request."""
    focus: set[str] = set(grep_files)
    focus.update(match.group(1) for match in _FILE_PATH_RE.finditer(user_request))
    for milestone in (previous_plan or {}).get("milestones", []):
        focus.update(str(path) for path in milestone.get("target_files") or [])
    focus_names = [pattern for pattern in patterns if _IDENT_RE.fullmatch(pattern)]
    budget = get_settings().runtime.context.repo_map_tokens_orchestrator
    result = repo_map_for_workspace(
        workspace_root,
        focus_files=sorted(path for path in focus if path),
        focus_names=focus_names,
        budget_tokens=budget,
    )
    if result is None or not result.text:
        return ""
    print(f"  [CodeIndex] repo map {len(result.text)} chars, {result.files} files, {result.elapsed_ms:.0f} ms")
    return f"### Repo map (ranked)\n```\n{result.text}\n```\n"


def run_orchestration_explore(
    *,
    user_request: str,
    run_kind: str,
    parent_plan_id: Optional[str],
    previous_plan: Optional[dict[str, Any]],
    orientation_block: str,
    triage_report: Optional[dict[str, Any]],
    orchestrator_md: str,
    model: ModelChoice,
    explore_mode: str,
    session: Optional[TelemetryContext],
    emitter: Optional[EventEmitter],
    preference_brief: str = "",
) -> dict[str, Any]:
    """Exploration loop ending in a validated plan JSON object."""
    budget = explore_budget(explore_mode)
    print(f"  [Orchestrator] Exploration mode={explore_mode} (budget={budget} tool calls)")

    if emitter:
        emitter.emit("orchestrator.explore.started", run_kind=run_kind, mode=explore_mode, budget=budget)

    user_turn = (
        f"{orientation_block}\n\n"
        f"## Run Mode\n{run_kind}\n\n"
        f"## Parent Plan\n{parent_plan_id or '(none)'}\n\n"
    )
    pref = (preference_brief or "").strip()
    if pref:
        user_turn += (
            "## User Preferences (authoritative — captured in Ask mode)\n"
            f"{pref}\n\n"
            "Treat these as established product constraints. Do not re-ask them.\n\n"
        )
    user_turn += f"## User Request\n{user_request}\n\n"
    if previous_plan:
        user_turn += (
            "## Previous Plan (summary)\n"
            f"```json\n{json.dumps(previous_plan, indent=2)[:8000]}\n```\n\n"
        )
    if triage_report:
        brief_text = triage_report.get("escalation_brief_text")
        if brief_text:
            user_turn += (
                "## Escalation Brief (authoritative — verified earlier this run)\n"
                f"{brief_text}\n\n"
                "Treat the brief as established fact. Do not re-derive its "
                "findings; plan the remaining work.\n\n"
            )
        user_turn += (
            "## Read-only Triage Report\n"
            f"```json\n{json.dumps(triage_report, indent=2)[:8000]}\n```\n\n"
        )
    user_turn += (
        f"{_EXPLORE_TOOLS_MD}{code_nav_tools_md()}\n"
        "Explore the workspace with read-only tools, then emit "
        '`{"action": "plan", "plan": {...}}`.'
    )

    conversation: list[dict[str, Any]] = [{"role": "user", "content": user_turn}]
    read_ledger = ReadLedger.from_settings(16)
    tool_call_count = 0
    non_json_retries = 0

    while tool_call_count < budget:
        messages = trim_conversation(conversation, max_turns=16)
        span_model = span_model_name(model, "orchestrator")
        with span_llm_call("orchestrator", "explore", span_model, session=session):
            llm_result = call_llm(
                messages=messages,
                model=model,
                max_tokens=get_settings().roles.orchestrator.max_tokens,
                system_prompt=orchestrator_md,
                json_mode=True,
                role="orchestrator",
                stream_context=stream_context_for(
                    emitter,
                    "orchestrator",
                    phase="explore",
                    output_kind="json",
                ),
            )

        raw = llm_result.text.strip()
        parsed = parse_agent_turn(raw)
        if parsed is None:
            non_json_retries += 1
            if non_json_retries >= _NON_JSON_RETRIES:
                raise RuntimeError(
                    "Orchestrator exploration failed: invalid JSON after retries."
                )
            conversation.append({"role": "assistant", "content": raw})
            conversation.append({
                "role": "user",
                "content": (
                    "Invalid JSON. Emit a tool call "
                    '{"tool": "...", "args": {...}, "reasoning": "..."} '
                    'or final plan {"action": "plan", "plan": {...}}.'
                ),
            })
            continue
        non_json_retries = 0

        if parsed.get("action") == "plan":
            plan = parsed.get("plan")
            if not isinstance(plan, dict):
                conversation.append({"role": "assistant", "content": raw})
                conversation.append({
                    "role": "user",
                    "content": '"plan" must be a JSON object when action is "plan".',
                })
                continue
            error = validate_plan_payload(plan)
            if error:
                conversation.append({"role": "assistant", "content": raw})
                conversation.append({
                    "role": "user",
                    "content": f"Plan rejected: {error}. Fix and emit action=plan again.",
                })
                continue
            if emitter:
                emitter.emit(
                    "orchestrator.explore.finished",
                    tool_calls=tool_call_count,
                    mode=explore_mode,
                )
            return plan

        calls, call_error, call_note = _extract_explore_calls(parsed)
        if call_error:
            conversation.append({"role": "assistant", "content": raw})
            conversation.append({"role": "user", "content": call_error})
            continue

        batch_results: list[str] = []
        for call in calls:
            tool_name = str(call.get("tool", "") or "")
            tool_args = normalize_tool_args(tool_name, call.get("args", {}) or {})
            reasoning = str(call.get("reasoning", "") or "")

            if tool_name not in _ORCHESTRATOR_READ_TOOLS | active_nav_tools():
                batch_results.append(
                    f"Tool `{tool_name}` is not available during exploration. "
                    f"Allowed: {sorted(_ORCHESTRATOR_READ_TOOLS)}"
                )
                continue

            contract_error = validate_tool_call(tool_name, tool_args)
            if contract_error:
                tool_call_count += 1
                batch_results.append(render_tool_feedback(tool_name, contract_error))
                continue

            print(
                f"  [Orchestrator] explore[{tool_call_count + 1}]: "
                f"{tool_name}({list(tool_args.keys())}) — {reasoning[:80]}"
            )
            if emitter:
                emitter.emit(
                    "tool.called",
                    tool=tool_name,
                    args=compact_event_args(tool_args),
                    args_keys=list(tool_args.keys()),
                    reasoning=reasoning,
                    call_index=tool_call_count + 1,
                    role="orchestrator",
                    phase="explore",
                )

            started = time.perf_counter()
            with span_tool_call(tool_name, "orchestrator_explore", session=session):
                tool_result = dispatch(tool_name, tool_args)
            if tool_name in ("read_file", "read_symbol"):
                tool_result = read_ledger.observe(tool_args, tool_result, len(conversation))
            tool_call_count += 1
            duration_ms = (time.perf_counter() - started) * 1000.0

            if emitter:
                emitter.emit(
                    "tool.result",
                    tool=tool_name,
                    success=tool_result.get("success", False),
                    call_index=tool_call_count,
                    role="orchestrator",
                    phase="explore",
                    **event_diagnostics(tool_name, tool_args, tool_result, duration_ms),
                )

            batch_results.append(render_tool_feedback(tool_name, tool_result))

        feedback = "\n\n".join(batch_results)
        if call_note:
            feedback = f"{call_note}\n\n{feedback}"
        conversation.append({"role": "assistant", "content": raw})
        conversation.append({"role": "user", "content": feedback})
        read_ledger.commit(len(conversation) - 1)

    raise RuntimeError(
        f"Orchestrator exploration exhausted budget ({budget} tool calls) "
        "without emitting action=plan."
    )


def _workspace_has_meaningful_code(workspace_root: Path) -> bool:
    count = 0
    for path in workspace_root.rglob("*"):
        if not path.is_file() or any(part in _SKIP_DIRS for part in path.parts):
            continue
        if path.name in {".gitkeep", "pytest.ini"}:
            continue
        if path.suffix.lower() in _TEXT_SUFFIXES or path.suffix == "":
            count += 1
            if count >= 2:
                return True
    return False


def _grep_patterns_from_request(
    user_request: str,
    previous_plan: Optional[dict[str, Any]],
) -> list[str]:
    patterns: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        token = raw.strip()
        if not token or token in seen:
            return
        seen.add(token)
        patterns.append(token)

    for match in _FILE_PATH_RE.finditer(user_request):
        _add(Path(match.group(1)).name)
        _add(match.group(1).replace("workspace/", ""))

    for match in _QUOTED_RE.finditer(user_request):
        _add(match.group(1))

    for match in _PORT_RE.finditer(user_request):
        _add(match.group(0))

    for match in _URL_RE.finditer(user_request):
        _add(match.group(0))

    plan = previous_plan or {}
    for milestone in plan.get("milestones", []):
        for raw in milestone.get("target_files", []):
            _add(str(raw))
            _add(Path(str(raw)).name)

    # Common defect tokens when the user did not quote them.
    for token in ("error", "fail", "bug", "fix", "localhost", "Exception"):
        if token.lower() in user_request.lower():
            _add(token)

    return patterns


def _extract_explore_calls(
    parsed: dict,
) -> tuple[list[dict], Optional[str], Optional[str]]:
    raw_calls = parsed.get("calls")
    if isinstance(raw_calls, list) and raw_calls:
        calls = [c for c in raw_calls if isinstance(c, dict)]
        if not calls:
            return [], 'The "calls" array must contain tool objects.', None
        if len(calls) > MAX_ORCHESTRATOR_BATCH_CALLS:
            return calls[:MAX_ORCHESTRATOR_BATCH_CALLS], None, (
                f"NOTE: batch truncated to {MAX_ORCHESTRATOR_BATCH_CALLS} calls."
            )
        return calls, None, None
    if parsed.get("tool"):
        return [parsed], None, None
    return [], (
        'Emit {"tool": "...", "args": {...}, "reasoning": "..."} '
        'or {"action": "plan", "plan": {...}}.'
    ), None
