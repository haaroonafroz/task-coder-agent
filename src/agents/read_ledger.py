"""Skip re-sending ``read_file`` results the model can already see.

A repeat read is only redundant while the earlier result is still inside the
conversation window that the next LLM call receives. The loops trim with
``trim_conversation(conversation, max_turns)``, which keeps index 0 and the last
``max_turns - 1`` messages. An entry is therefore only reused while its message
index is still in that window, so the "unchanged" reply never points at content
the model cannot see.

Lifecycle, per loop turn:
1. ``observe`` right after dispatching a read, with the conversation length
   before this turn's two messages (assistant + user) are appended;
2. ``commit`` right after appending the user message that carries the results.
"""

from __future__ import annotations

import hashlib
from typing import Any

from src.settings import get_settings

Key = tuple[str, int, int]


class ReadLedger:
    def __init__(self, max_turns: int, *, enabled: bool = True) -> None:
        self.max_turns = max(1, int(max_turns))
        self.enabled = enabled
        self._delivered: dict[Key, tuple[str, int]] = {}  # key -> (digest, message index)
        self._pending: dict[Key, str] = {}  # reads in the current batch

    @classmethod
    def from_settings(cls, max_turns: int) -> "ReadLedger":
        return cls(max_turns, enabled=get_settings().runtime.context.read_file_dedupe)

    def observe(self, args: dict[str, Any], result: dict[str, Any], conversation_len: int) -> dict[str, Any]:
        """Return ``result``, or an ``unchanged`` stub when the model already has it."""
        del args  # the key comes from the result, which carries the resolved range
        if not self.enabled or not result.get("success") or result.get("unchanged"):
            return result
        if "content" not in result or "workspace_relative_path" not in result:
            return result

        key = _key(result)
        digest = hashlib.sha1(str(result.get("content", "")).encode("utf-8")).hexdigest()

        if self._pending.get(key) == digest:
            return _stub(result)
        prior = self._delivered.get(key)
        if prior is not None and prior[0] == digest and self._visible(prior[1], conversation_len + 2):
            return _stub(result)

        self._pending[key] = digest
        return result

    def commit(self, message_index: int) -> None:
        """Mark this batch's delivered reads as visible at ``message_index``."""
        for key, digest in self._pending.items():
            self._delivered[key] = (digest, message_index)
        self._pending = {}

    def record_visible(self, result: dict[str, Any], message_index: int) -> None:
        """Register content already placed in the conversation (e.g. prefetch)."""
        if not self.enabled or not result.get("success") or "content" not in result:
            return
        digest = hashlib.sha1(str(result.get("content", "")).encode("utf-8")).hexdigest()
        self._delivered[_key(result)] = (digest, message_index)

    def _visible(self, index: int, next_len: int) -> bool:
        """Mirror ``trim_conversation``: index 0 is always kept; otherwise the last max_turns-1."""
        if index == 0 or next_len <= self.max_turns:
            return True
        return index >= next_len - (self.max_turns - 1)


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
