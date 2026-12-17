"""Reconstruct line visibility only from the retained, rendered messages."""

from __future__ import annotations

from collections.abc import Callable

from src.agents.tool_feedback import render_read_block, render_tool_feedback
from src.prompt_history import Delivery, ReadBrief, ReadSource, ToolFeedback
from src.settings import get_settings
from src.tools.file_ops import FileRead


class ReadLedger:
    def __init__(self, *, enabled: bool = True, scope: object | None = None) -> None:
        self.enabled = enabled
        self.scope = scope if scope is not None else object()

    @classmethod
    def from_settings(cls, *, scope: object | None = None) -> "ReadLedger":
        return cls(enabled=get_settings().runtime.context.read_file_dedupe, scope=scope)

    def _source(self, result: dict) -> ReadSource | None:
        if not isinstance(result, FileRead) or not result.version or result.partial:
            return None
        # Both path fields are canonicalized at the tool boundary.
        return self.scope, result["cwd"], result["workspace_relative_path"], result.version

    def record_prefetch(self, result: dict, brief: ReadBrief) -> None:
        """Only called after the entire rendered block passed both budgets."""
        source = self._source(result)
        if source and self.enabled:
            brief.prefetched.setdefault(source, set()).update(
                range(result["start_line"], result["end_line"] + 1)
            )

    def _visible(self, source: ReadSource, window: list[dict]) -> set[int]:
        lines: set[int] = set()
        for message in window:
            if isinstance(message, ReadBrief):
                lines.update(message.prefetched.get(source, ()))
            elif isinstance(message, ToolFeedback):
                for read in message.reads.values():
                    if read.source == source:
                        lines.update(read.shown)
        return lines

    def append(
        self, tool: str, result: dict, window: list[dict], *,
        limit: int | None = None, mask: bool = False,
        render: Callable = render_tool_feedback,
    ) -> dict:
        """Append a bounded read block and return diagnostics for this call."""
        feedback: ToolFeedback = window[-1]
        ctx = get_settings().runtime.context
        if not ctx.text_tool_results or not result.get("success") or "content" not in result:
            # A clipped JSON fragment does not prove which lines survived.
            feedback.blocks.append(render(tool, result))
            return result
        budget = max(1, ctx.tool_result_max_chars)
        if limit is not None:
            budget = min(limit, budget)
        source = self._source(result) if self.enabled else None
        visible = self._visible(source, window) if source and not result.fresh else set()
        page = render_read_block(tool, result, visible, limit=budget, mask=mask)
        index = len(feedback.blocks)
        feedback.blocks.append(page.text)
        if source and page.referenced:
            # Keep a bounded, already masked fallback for CM06 eviction. A
            # restored page can itself be truncated, so retain its actual lines.
            full = render_read_block(tool, result, set(), limit=budget, mask=mask)
            feedback.reads[index] = Delivery(source, page.shown, page.referenced, full.text, full.shown)
        elif source and page.shown:
            feedback.reads[index] = Delivery(source, page.shown)

        stats = dict(
            result, new_lines=len(page.shown), visible_lines=len(page.referenced),
            next_offset=page.next_offset, truncated=page.next_offset is not None,
        )
        if page.referenced and len(page.referenced) == result["end_line"] - result["start_line"] + 1:
            stats["unchanged"] = True
            stats.pop("content", None)
        return stats
