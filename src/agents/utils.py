"""
Shared utilities for all agent phases.

Contains JSON parsing, conversation management, and filesystem helpers
used by orchestrator, worker, and validator.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from src.prompt_history import ToolFeedback


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def _looks_like_tool_call_attempt(text: str) -> bool:
    """Heuristic: model tried a tool call but JSON did not parse."""
    lowered = text.lower()
    return (
        '"tool"' in lowered
        or '"write_file"' in lowered
        or '"patch_file"' in lowered
        or '"read_file"' in lowered
        or "<tool_call>" in lowered
        or "<function=" in lowered
    )


def _strip_thinking_markers(text: str) -> str:
    """Remove leaked Qwen thinking blocks before parsing agent output."""
    cleaned = re.sub(
        r"<(?:think|redacted_reasoning)>.*?</(?:think|redacted_reasoning)>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return cleaned.strip()


def _normalize_tool_call_dict(
    tool: str,
    args: Any,
    *,
    reasoning: str = "",
) -> dict[str, Any]:
    return {
        "tool": tool.strip(),
        "args": args if isinstance(args, dict) else {},
        "reasoning": reasoning.strip(),
    }


def _parse_xml_parameters(inner: str) -> dict[str, Any]:
    args: dict[str, Any] = {}
    if not inner:
        return args
    for match in re.finditer(
        r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
        inner,
        flags=re.DOTALL | re.IGNORECASE,
    ):
        args[match.group(1).strip()] = match.group(2).strip()
    if args:
        return args
    stripped = inner.strip()
    if stripped.startswith("{"):
        payload = _load_json_candidate(stripped, repair=True)
        if isinstance(payload, dict):
            value = payload.get("arguments", payload.get("args", payload))
            return value if isinstance(value, dict) else {}
    return args


def parse_xml_tool_calls(text: str) -> Optional[dict[str, Any]]:
    """
    Parse Qwen-style XML tool blocks into the harness JSON tool-call shape.

    Supports:
      - ``<tool_call><function=git_diff></function></tool_call>``
      - ``<tool_call>{"name":"read_file","arguments":{...}}</tool_call>``
      - ``<tool_call><function=read_file><parameter=file_path>app.py</parameter></function></tool_call>``
    """
    calls: list[dict[str, Any]] = []
    blocks = re.findall(
        r"<tool_call>\s*(.*?)\s*</tool_call>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if blocks:
        for block in blocks:
            block = block.strip()
            if not block:
                continue
            if block.startswith("{"):
                payload = _load_json_candidate(block, repair=True)
                if isinstance(payload, dict):
                    tool = payload.get("tool") or payload.get("name")
                    args = payload.get("args", payload.get("arguments", {}))
                    if tool:
                        calls.append(
                            _normalize_tool_call_dict(
                                str(tool),
                                args,
                            )
                        )
                        continue
            fn_match = re.search(
                r"<function=([^>\s/]+)(?:\s[^>]*)?>\s*(.*?)\s*</function>",
                block,
                flags=re.DOTALL | re.IGNORECASE,
            )
            if fn_match:
                calls.append(
                    _normalize_tool_call_dict(
                        fn_match.group(1),
                        _parse_xml_parameters(fn_match.group(2)),
                    )
                )
                continue
            bare = re.match(r"<function=([^>/\s]+)\s*/?>", block, re.IGNORECASE)
            if bare:
                calls.append(_normalize_tool_call_dict(bare.group(1), {}))
    else:
        for match in re.finditer(
            r"<function=([^>\s/]+)(?:\s[^>]*)?>\s*(.*?)\s*</function>",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        ):
            calls.append(
                _normalize_tool_call_dict(
                    match.group(1),
                    _parse_xml_parameters(match.group(2)),
                )
            )

    if not calls:
        return None
    if len(calls) == 1:
        return calls[0]
    return {"calls": calls}


def parse_agent_turn(text: str) -> Optional[dict]:
    """
    Parse one agent turn from JSON or local-model XML tool-call output.

    Tries strict/recovered JSON first, then Qwen-style ``<tool_call>`` blocks.
    """
    cleaned = _strip_thinking_markers(text)
    parsed = parse_json_from_text(cleaned)
    if parsed is not None:
        return parsed
    xml_parsed = parse_xml_tool_calls(cleaned)
    if xml_parsed is not None:
        print("    [Parser] Recovered XML/Qwen tool-call format.")
        return xml_parsed
    return None


def _load_json_candidate(text: str, *, repair: bool = False) -> Optional[Any]:
    """
    Parse one JSON candidate string.

    If repair=True, attempts recovery via json-repair before giving up.
    json-repair is an optional dependency; failure is silently ignored.
    """
    if repair:
        try:
            import json_repair
            return json_repair.loads(text)
        except Exception:
            return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def parse_json_from_text(text: str) -> Optional[dict]:
    """
    Extract and parse the first JSON object from a text string.

    Tries three candidate extraction strategies in order:
      1. The full stripped text (model emitted clean JSON)
      2. A fenced ```json ... ``` block
      3. A greedy {…} match

    For each candidate, first tries strict json.loads, then json-repair.
    """
    candidates: list[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        candidates.append(fence_match.group(1))

    greedy_match = re.search(r"\{.*\}", text, re.DOTALL)
    if greedy_match:
        candidates.append(greedy_match.group())

    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)

        parsed = _load_json_candidate(candidate, repair=False)
        if isinstance(parsed, dict):
            return parsed

        parsed = _load_json_candidate(candidate, repair=True)
        if isinstance(parsed, dict):
            print("    [Parser] Recovered malformed JSON via json-repair.")
            return parsed

    return None


# ---------------------------------------------------------------------------
# Conversation helpers
# ---------------------------------------------------------------------------

def flatten_conversation(conversation: list[dict]) -> str:
    """Serialise a multi-turn conversation into a single prompt string."""
    parts = []
    for msg in conversation:
        role = msg["role"].upper()
        parts.append(f"[{role}]\n{msg['content']}")
    return "\n\n".join(parts)


def trim_conversation(conversation: list[dict], max_turns: int = 12) -> list[dict]:
    """Keep the brief and the longest recent suffix of complete exchanges.

    Each assistant message and its following user feedback form one unit,
    including batched results and parse errors. Standalone retry feedback
    forms its own unit. The newest unit always fits, even if a tiny message
    limit must grow to two (brief + retry) or three (brief + pair).
    """
    if len(conversation) <= max_turns or len(conversation) <= 1:
        return conversation.copy()

    end = len(conversation)
    start = end
    while start > 1:
        previous = start - 1
        if (
            previous > 1
            and conversation[previous]["role"] == "user"
            and conversation[previous - 1]["role"] == "assistant"
        ):
            previous -= 1
        if start != end and 1 + end - previous > max_turns:
            break
        start = previous
    return [conversation[0], *conversation[start:]]


def begin_tool_exchange(conversation: list[dict], raw: str, max_turns: int | None = None) -> list[dict]:
    """Reserve the actual feedback message before deciding which reads to repeat.

    The caller finishes the feedback after rendering the batch. Live agents
    defer trimming until the provider counts the complete prompt.
    """
    conversation.extend([
        {"role": "assistant", "content": raw},
        ToolFeedback(),
    ])
    return conversation if max_turns is None else trim_conversation(conversation, max_turns)


def validate_plan_payload(parsed: dict) -> Optional[str]:
    """Return an error string when a plan dict is invalid, else None."""
    milestones = parsed.get("milestones")
    if not isinstance(milestones, list) or not milestones:
        return "plan must contain a non-empty 'milestones' list"
    for i, ms in enumerate(milestones):
        if not isinstance(ms, dict) or not ms.get("id"):
            return f"milestone #{i + 1} is missing an 'id'"
        if not ms.get("target_files"):
            return f"milestone '{ms.get('id')}' must list 'target_files'"
        criteria = ms.get("acceptance_criteria")
        if (
            not isinstance(criteria, list)
            or not criteria
            or any(not isinstance(item, str) or not item.strip() for item in criteria)
        ):
            return (
                f"milestone '{ms.get('id')}' must include a non-empty "
                "'acceptance_criteria' list of non-empty strings"
            )
        profile = str(ms.get("validation_profile", "auto")).lower()
        if profile not in {"auto", "ui", "python", "lint", "structural"}:
            return (
                f"milestone '{ms.get('id')}' has unsupported "
                f"validation_profile '{profile}'"
            )
        if "validation_contract" in ms:
            return (
                f"milestone '{ms.get('id')}' must not include "
                "'validation_contract'; provide high-level intent only"
            )
    return None


# ---------------------------------------------------------------------------
# Failure fingerprinting (replan dedup / repeated-error circuit breaker)
# ---------------------------------------------------------------------------

_ERROR_LINE_KEYS = (
    "error", "assert", "failed", "exception", "not found", "denied",
    "no module", "traceback", "exit code", "returncode",
)


def failure_signature(
    milestone_id: str,
    command: str,
    contract_output: str,
    returncode: Optional[int],
) -> str:
    """
    Stable fingerprint of a validation failure.

    LLM verdicts paraphrase their guidance every time, so text comparison
    cannot dedup repeated replan loops. This fingerprint keys on the
    deterministic facts — milestone, contract command, exit code, and the
    first error-looking output line — normalised to strip file paths, line
    numbers, and digits so the SAME underlying failure always maps to the
    SAME signature across retries and replans.
    """
    err_line = ""
    for line in (contract_output or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if any(key in stripped.lower() for key in _ERROR_LINE_KEYS):
            err_line = stripped
            break

    norm = re.sub(r"[\w./\\-]+\.py", "<file>", err_line.lower())
    norm = re.sub(r"\d+", "<n>", norm)
    norm = re.sub(r"\s+", " ", norm).strip()

    base = (
        f"{milestone_id}|rc={returncode}|"
        f"{(command or '').strip().lower()}|{norm}"
    )
    return hashlib.sha1(base.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------

def target_files_exist(target_files: list[str]) -> tuple[bool, list[str]]:
    """
    Check which target files are present on disk.

    Returns:
        (all_exist, missing_list) — missing_list is empty when all_exist is True.
    """
    from src.tools.paths import resolve_workspace_path
    missing = []
    for rel in target_files:
        p = resolve_workspace_path(rel)
        if not p.exists():
            missing.append(rel)
    return (len(missing) == 0, missing)


# ---------------------------------------------------------------------------
# Planning -> worker handoff pointers (milestone.context_refs)
# ---------------------------------------------------------------------------

CONTEXT_REFS_MAX = 6
CONTEXT_REF_MAX_SPAN = 120
_CONTEXT_REF_DEFAULT_SPAN = 40
_LINE_RANGE_RE = re.compile(r"\s*(\d+)\s*(?:-\s*(\d+))?\s*")


def sanitize_context_refs(refs: Any, workspace_root: Path) -> list[dict[str, Any]]:
    """Keep only pointers that resolve to a readable, non-sensitive workspace file.

    Output items are ``{"path", "start", "end", "symbol", "why"}``. Never raises:
    anything malformed is dropped.
    """
    try:
        return _sanitize_context_refs(refs, workspace_root)
    except Exception:
        return []


def _sanitize_context_refs(refs: Any, workspace_root: Path) -> list[dict[str, Any]]:
    # Imported here: src.tools imports agent helpers indirectly, so a module-level
    # import would create a cycle.
    from src.tools.paths import is_sensitive_workspace_path, normalize_workspace_path

    if not isinstance(refs, list):
        return []
    root = workspace_root.resolve()
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int, int]] = set()
    for item in refs:
        if len(out) >= CONTEXT_REFS_MAX:
            break
        if not isinstance(item, dict):
            continue
        raw_path = normalize_workspace_path(str(item.get("path", "")).strip())
        if not raw_path:
            continue
        target = root / raw_path
        try:
            rel = str(target.resolve().relative_to(root))
        except ValueError:
            continue
        if is_sensitive_workspace_path(target) or not target.is_file():
            continue
        try:
            total = len(target.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            continue
        span = _parse_line_range(item.get("lines"))
        if span is None or total == 0:
            continue
        start, end = span
        start = max(1, start)
        end = min(end, total)
        if start > total or end < start:
            continue
        if end - start + 1 > CONTEXT_REF_MAX_SPAN:
            end = start + CONTEXT_REF_MAX_SPAN - 1
        key = (rel, start, end)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "path": rel,
            "start": start,
            "end": end,
            "symbol": str(item.get("symbol") or "").strip()[:80],
            "why": str(item.get("why") or "").strip()[:160],
        })
    return out


def _parse_line_range(raw: Any) -> Optional[tuple[int, int]]:
    """Parse ``"a-b"`` or ``"a"``; a single line expands to a fixed-size window."""
    match = _LINE_RANGE_RE.fullmatch(str(raw if raw is not None else "1"))
    if match is None:
        return None
    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) else start + _CONTEXT_REF_DEFAULT_SPAN
    return start, max(start, end)
