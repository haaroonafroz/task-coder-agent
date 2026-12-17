"""Suppress identical reads only while their source message is still visible.

The caller supplies the retained window including the current batch's feedback
message. A replacement with equal text or the same position is a new message.
"""

from __future__ import annotations

import hashlib
from typing import Any

from src.prompt_history import ToolFeedback
from src.settings import get_settings

Key = tuple[str, int, int]


class ReadLedger:
    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._delivered: dict[Key, tuple[str, dict | None]] = {}

    @classmethod
    def from_settings(cls) -> "ReadLedger":
        return cls(enabled=get_settings().runtime.context.read_file_dedupe)

    def observe(self, result: dict[str, Any], window: list[dict]) -> dict[str, Any]:
        """Associate a new read with the feedback message receiving this batch."""
        if not self.enabled or not window or not result.get("success") or result.get("unchanged"):
            return result
        if "content" not in result or "workspace_relative_path" not in result:
            return result

        key = _key(result)
        digest = hashlib.sha1(str(result["content"]).encode("utf-8")).hexdigest()
        prior = self._delivered.get(key)
        feedback = window[-1]
        read = (key, digest)
        if prior and prior[0] == digest:
            # A cut can promote a former repeat into the new visible source.
            source = next(
                (m for m in window if m is prior[1] or (isinstance(m, ToolFeedback) and read in m.sources)),
                None,
            )
            if source is not None:
                if isinstance(feedback, ToolFeedback) and isinstance(source, ToolFeedback):
                    index = source.sources[read]
                    if source is not feedback and index < len(source.blocks):
                        feedback.repeats[len(feedback.blocks)] = (read, source.blocks[index])
                return _stub(result)

        # Tool messages own their delivery metadata. Avoid retaining discarded
        # conversations in the ledger. A prefetched brief is pinned by identity.
        if isinstance(feedback, ToolFeedback):
            feedback.sources[read] = len(feedback.blocks)
            self._delivered[key] = (digest, None)
        else:
            self._delivered[key] = (digest, feedback)
        return result


def _key(result: dict[str, Any]) -> Key:
    start = int(result.get("start_line", 1) or 1)
    end = int(result.get("end_line", start - 1))
    return (str(result.get("workspace_relative_path", "")), start, end)


def _stub(result: dict[str, Any]) -> dict[str, Any]:
    path, start, end = _key(result)
    return {
        "success": True,
        "unchanged": True,
        "workspace_relative_path": path,
        "start_line": start,
        "end_line": end,
        "total_lines": result.get("total_lines", 0),
        "note": (
            f"Unchanged: identical to the read_file result for {path} L{start}-{end} "
            "shown earlier in this conversation. Content not repeated."
        ),
    }
