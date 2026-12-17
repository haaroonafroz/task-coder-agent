"""Render tool results as compact, model-facing text.

Replaces ``json.dumps(result, indent=2)[:4000]`` for the agent loops. Text
renderers (file contents, grep hits, directory trees) keep their content
unescaped and cut on line boundaries. Everything else, and every failure,
falls back to compact JSON.

With ``runtime.context.text_tool_results`` off, output is byte-identical to the
previous ``compact_tool_result`` wrapping, so the flag gives a clean A/B.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Any, Callable, Optional

from src.agents.tool_diagnostics import compact_tool_result, redact_text
from src.settings import get_settings

# Keys dropped from JSON bodies of file tools: absolute paths are noise for
# the model, the relative path is already in the result.
_FILE_TOOLS = frozenset({"read_file", "write_file", "patch_file", "list_directory", "search_grep"})
_NOISE_KEYS = frozenset({"path", "cwd"})
_HINT_KEY = "hint"
_BACKTICK_RUN = re.compile(r"`+")


def _context():
    return get_settings().runtime.context


def _json_body(tool_name: str, result: dict[str, Any]) -> str:
    cleaned = result
    if tool_name in _FILE_TOOLS:
        cleaned = {k: v for k, v in result.items() if k not in _NOISE_KEYS}
    return json.dumps(cleaned, separators=(",", ":"), default=str)


def _truncate(body: str, limit: int) -> str:
    if len(body) <= limit:
        return body
    note = f"\n[output truncated at {limit} chars]"
    budget = max(0, limit - len(note))
    cut = body.rfind("\n", 0, budget)
    if cut <= 0:
        cut = budget
    return body[:cut] + note


def _footer(next_offset: Any) -> str:
    return f"[truncated - continue with read_file offset={next_offset}]"


def _render_outline(result: dict[str, Any], limit: int) -> str:  # noqa: ARG001
    symbols = result.get("symbols") or []
    lines = [f"{result.get('path')} ({len(symbols)} symbols, {result.get('total_lines', 0)} lines)"]
    for sym in symbols:
        depth = "  " if sym.get("kind") == "method" else ""
        lines.append(f"{depth}L{sym.get('start_line')}-{sym.get('end_line')} {sym.get('signature')}")
    if result.get("truncated"):
        lines.append("(outline truncated)")
    return "\n".join(lines)


def _render_find_symbol(result: dict[str, Any], limit: int) -> str:  # noqa: ARG001
    matches = result.get("matches") or []
    lines = [f"find_symbol `{result.get('name')}`: {result.get('total', len(matches))} definition(s)"]
    for item in matches:
        lines.append(f"{item.get('path')} L{item.get('start_line')}-{item.get('end_line')} {item.get('signature')}")
    return "\n".join(lines)


def _render_find_references(result: dict[str, Any], limit: int) -> str:  # noqa: ARG001
    refs = result.get("refs") or []
    total = result.get("total", len(refs))
    lines = [f"{total} references to `{result.get('name')}` (showing {len(refs)})"]
    for ref in refs:
        where = f" [{ref.get('enclosing')}]" if ref.get("enclosing") else ""
        lines.append(f"{ref.get('path')}:{ref.get('line')}{where} {ref.get('text', '')}".rstrip())
    return "\n".join(lines)


def _render_repo_map(result: dict[str, Any], limit: int) -> str:  # noqa: ARG001
    return f"repo map: {result.get('files', 0)} files\n{result.get('map', '')}"


@dataclass(frozen=True)
class ReadPage:
    text: str
    shown: frozenset[int] = frozenset()
    referenced: frozenset[int] = frozenset()
    next_offset: int | None = None


def _spans(numbers: list[int]):
    """Group sorted line numbers into inclusive ranges."""
    for _, group in groupby(enumerate(numbers), key=lambda item: item[1] - item[0]):
        span = [n for _, n in group]
        yield span[0], span[-1]


def _read_page(
    result: dict, limit: int, visible: set[int], *, mask: bool = False,
) -> ReadPage:
    """Budget headers, missing spans and the continuation together."""
    path = result.get("workspace_relative_path", "?")
    start = int(result.get("start_line", 1) or 1)
    total = result.get("total_lines", 0)
    suffix = f" ({result['symbol']})" if result.get("symbol") else ""
    content = result.get("content", "")
    original = content.splitlines()
    if not original:
        return ReadPage(f"{path} (no lines in range; file has {total} lines){suffix}"[:limit])

    # Mask before fitting. A substitution can change length or even span a newline.
    lines = redact_text(content, limit=sys.maxsize).splitlines() if mask else original
    end = start + len(original) - 1
    certain = (
        len(lines) == len(original) and end == result.get("end_line")
        and not getattr(result, "partial", False)
    )
    if not certain:
        visible = set()
    eligible = {start + i for i, line in enumerate(lines) if certain and line == original[i]}
    numbers = range(start, start + len(lines))
    known = sorted(eligible.intersection(visible))
    missing = [n for n in numbers if n not in visible or n not in eligible]
    more = result.get("next_offset") if result.get("truncated") else None
    prefix = ""
    if known:
        spans = ", ".join(f"L{a}-{b}" for a, b in _spans(known))
        prefix = f"{path}{suffix} already visible: {spans}."
        if not missing:
            prefix = f"Unchanged: {prefix} Content not repeated."

    def compose(count: int) -> ReadPage:
        parts = [prefix] if prefix else []
        for first, last in _spans(missing[:count]):
            parts.append(f"{path} L{first}-{last} of {total}{suffix}")
            parts.extend(lines[first - start:last - start + 1])
        offset = missing[count] if count < len(missing) else more
        if offset:
            parts.append(_footer(offset))
        return ReadPage(
            "\n".join(parts), frozenset(eligible.intersection(missing[:count])),
            frozenset(known), offset,
        )

    full = compose(len(missing))
    if len(full.text) <= limit:
        return full
    # Reserve the footer while finding the largest prefix of complete lines.
    low, high = 0, len(missing)
    while low + 1 < high:
        mid = (low + high) // 2
        if len(compose(mid).text) <= limit:
            low = mid
        else:
            high = mid
    if low:
        return compose(low)
    if known:
        # Many disjoint pointers may cost more than an ordinary read.
        return _read_page(result, limit, set(), mask=mask)
    footer = _footer(start)
    header = f"{path} L{start} (partial)\n"
    room = limit - len(header) - len(footer) - 1
    if room > 0 and lines:
        return ReadPage(header + lines[0][:room] + "\n" + footer, next_offset=start)
    return ReadPage((footer if len(footer) <= limit else f"offset={start}")[:limit], next_offset=start)


def _render_read_file(result: dict[str, Any], limit: int) -> str:
    return _read_page(result, limit, set()).text


def render_read_block(
    tool: str, result: dict, visible: set[int], *, limit: int, mask: bool = False,
) -> ReadPage:
    """Return exactly the model-facing block and its complete, unmasked lines."""
    header = f"Tool result for `{tool}`:\n"
    fence = _fence_for(result["content"])
    room = max(0, limit - len(header) - 2 * len(fence) - len("text\n\n"))
    page = _read_page(result, room, visible, mask=mask)
    block = f"{header}{fence}text\n{page.text}\n{fence}"
    if mask:
        masked = redact_text(block, limit=sys.maxsize)
        if masked != block:
            # A mask crossing a header boundary invalidates the page mapping.
            if page.referenced:
                return render_read_block(tool, result, set(), limit=limit, mask=True)
            return ReadPage(masked[:limit], next_offset=page.next_offset)
    if len(block) > limit:
        return ReadPage(page.text[:limit], next_offset=page.next_offset)
    return replace(page, text=block)


def _render_list_directory(result: dict[str, Any], limit: int) -> str:  # noqa: ARG001
    header = f"{result.get('count', 0)} entries"
    if result.get("truncated"):
        header += " (truncated)"
    return f"{header}\n{result.get('tree', '')}"


def _render_search_grep(result: dict[str, Any], limit: int) -> str:  # noqa: ARG001
    query = result.get("query", "")
    total_matches = result.get("total_matches", result.get("match_count", 0))
    total_files = result.get("total_files", 0)
    shown = result.get("match_count", 0)
    width = _context().grep_max_line_chars
    head = f"search_grep `{query}`: {total_matches} matching lines in {total_files} files (showing {shown})"

    if "files" in result:
        lines = [head]
        for item in result.get("files") or []:
            lines.append(f"{item.get('file')} ({item.get('count')})")
        return "\n".join(lines)

    # context_lines: {file: {line_no: text}} for lines around matches (search_grep
    # only fills it when context > 0). Match lines use ":", context lines "-".
    context_lines: dict[str, dict[str, str]] = result.get("context_lines") or {}
    by_file: dict[str, dict[int, tuple[str, str]]] = {}
    for match in result.get("matches") or []:
        file = str(match.get("file", ""))
        line_no = int(match.get("line_no") or 0)
        by_file.setdefault(file, {})[line_no] = (":", str(match.get("text", "")))
    for file, numbered in context_lines.items():
        if file not in by_file:
            continue
        for ctx_no, ctx_text in numbered.items():
            by_file[file].setdefault(int(ctx_no), ("-", str(ctx_text)))

    lines = [head]
    for file, numbered in by_file.items():
        lines.append(file)
        for line_no in sorted(numbered):
            sep, text = numbered[line_no]
            text = text.rstrip("\n")
            if len(text) > width:
                text = text[:width] + "…"
            lines.append(f"  {line_no}{sep} {text}")
    return "\n".join(lines)


_TEXT_RENDERERS: dict[str, Callable[[dict[str, Any], int], str]] = {
    "read_file": _render_read_file,
    "read_symbol": _render_read_file,
    "file_outline": _render_outline,
    "find_symbol": _render_find_symbol,
    "find_references": _render_find_references,
    "repo_map": _render_repo_map,
    "list_directory": _render_list_directory,
    "search_grep": _render_search_grep,
}


def render_tool_body(
    tool_name: str,
    result: dict[str, Any],
    *,
    limit: Optional[int] = None,
) -> tuple[str, str]:
    """Return ``(fence_language, body)`` for one tool result."""
    ctx = _context()
    effective = int(limit or ctx.tool_result_max_chars)
    if not ctx.text_tool_results:
        return "json", compact_tool_result(result, limit=effective)

    if result.get("success") and result.get("unchanged"):
        return "text", _truncate(str(result.get("note", "Unchanged.")), effective)
    renderer = _TEXT_RENDERERS.get(tool_name)
    if result.get("success") and renderer is not None:
        # Renderers that need budgeting (read_file) fit themselves; the generic
        # cut below is only a safety net.
        return "text", _truncate(renderer(result, effective), effective)
    return "json", _truncate(_json_body(tool_name, result), effective)


def _fence_for(body: str) -> str:
    longest = max((len(run) for run in _BACKTICK_RUN.findall(body)), default=0)
    return "`" * max(3, longest + 1)


def render_tool_feedback(
    tool_name: str,
    result: dict[str, Any],
    *,
    limit: Optional[int] = None,
    hint: Any = None,
) -> str:
    """Full message block: header line plus a fenced body.

    ``hint`` is rendered inside the fence after the body. When it is supplied,
    the ``hint`` key is removed from the body so it is not shown twice.
    """
    hint_text = hint.strip() if isinstance(hint, str) else ""
    if not _context().text_tool_results:
        # Legacy shape, byte-identical to the pre-change call sites.
        lang, body = render_tool_body(tool_name, result, limit=limit)
        if hint_text:
            body += f"\n\nHint: {hint_text}"
        return f"Tool result for `{tool_name}`:\n```{lang}\n{body}\n```"

    if hint_text:
        result = {k: v for k, v in result.items() if k != _HINT_KEY}
    lang, body = render_tool_body(tool_name, result, limit=limit)
    if hint_text:
        body = f"{body}\n\nHint: {hint_text}"
    fence = _fence_for(body)
    return f"Tool result for `{tool_name}`:\n{fence}{lang}\n{body}\n{fence}"
