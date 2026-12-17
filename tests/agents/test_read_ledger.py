"""Read deduplication ledger: only reuse results still inside the context window."""

from __future__ import annotations

from src.agents.read_ledger import ReadLedger
from src.agents.utils import trim_conversation


def _read(path: str, start: int, end: int, content: str) -> dict:
    return {
        "success": True,
        "content": content,
        "start_line": start,
        "end_line": end,
        "total_lines": 100,
        "workspace_relative_path": path,
        "path": "/abs/" + path,
        "cwd": "/abs",
    }


def test_repeat_within_window_is_unchanged() -> None:
    ledger = ReadLedger(max_turns=16)
    conversation = [{"role": "user", "content": "start"}]
    first = ledger.observe({}, _read("a.py", 1, 10, "x\n"), len(conversation))
    assert first.get("unchanged") is None
    ledger.commit(len(conversation) + 1)
    conversation += [{"role": "assistant", "content": "r"}, {"role": "user", "content": "result"}]
    second = ledger.observe({}, _read("a.py", 1, 10, "x\n"), len(conversation))
    assert second["unchanged"] is True
    assert "Content not repeated" in second["note"]
    assert "content" not in second


def test_changed_content_is_a_miss() -> None:
    ledger = ReadLedger(max_turns=16)
    ledger.observe({}, _read("a.py", 1, 10, "x\n"), 1)
    ledger.commit(2)
    result = ledger.observe({}, _read("a.py", 1, 10, "y\n"), 3)
    assert result.get("unchanged") is None


def test_same_batch_duplicate_is_a_hit() -> None:
    ledger = ReadLedger(max_turns=16)
    first = ledger.observe({}, _read("a.py", 1, 5, "z\n"), 1)
    second = ledger.observe({}, _read("a.py", 1, 5, "z\n"), 1)
    assert first.get("unchanged") is None
    assert second.get("unchanged") is True


def test_different_range_is_a_miss() -> None:
    ledger = ReadLedger(max_turns=16)
    ledger.observe({}, _read("a.py", 1, 5, "z\n"), 1)
    ledger.commit(2)
    result = ledger.observe({}, _read("a.py", 1, 6, "z\n"), 3)
    assert result.get("unchanged") is None


def test_entry_outside_window_is_a_miss() -> None:
    ledger = ReadLedger(max_turns=4)
    ledger.observe({}, _read("a.py", 1, 5, "z\n"), 1)
    ledger.commit(1)
    # Conversation grows well past the window, so message 1 is trimmed away.
    result = ledger.observe({}, _read("a.py", 1, 5, "z\n"), 10)
    assert result.get("unchanged") is None


def test_failed_and_unchanged_results_pass_through() -> None:
    ledger = ReadLedger(max_turns=16)
    failed = {"success": False, "error": "nope"}
    assert ledger.observe({}, failed, 1) is failed
    stub = {"success": True, "unchanged": True, "note": "n"}
    assert ledger.observe({}, stub, 1) is stub


def test_disabled_ledger_is_passthrough() -> None:
    ledger = ReadLedger(max_turns=16, enabled=False)
    result = _read("a.py", 1, 5, "z\n")
    assert ledger.observe({}, result, 1) is result
    assert ledger.observe({}, result, 1) is result


def test_record_visible_index_zero_is_always_visible() -> None:
    ledger = ReadLedger(max_turns=3)
    ledger.record_visible(_read("a.py", 1, 5, "prefetched\n"), 0)
    stub = ledger.observe({}, _read("a.py", 1, 5, "prefetched\n"), 50)
    assert stub["unchanged"] is True


def test_hits_only_when_message_is_still_sent_by_trim() -> None:
    """Drive a real conversation through the real trim; every stub must point at a message the next call sends."""
    max_turns = 6
    ledger = ReadLedger(max_turns=max_turns)
    conversation: list[dict] = [{"role": "user", "content": "prompt"}]
    contents = {"a.py": "A\n", "b.py": "B\n", "c.py": "C\n"}
    delivered: dict[str, dict] = {}  # path -> the user message object that carried its content
    stubs_seen = 0
    misses_after_window = 0
    pattern = ["a.py", "a.py", "b.py", "c.py"]  # consecutive repeats produce hits
    for turn in range(60):
        path = pattern[turn % len(pattern)]
        result = ledger.observe({}, _read(path, 1, 1, contents[path]), len(conversation))
        assistant = {"role": "assistant", "content": f"call {turn}"}
        if result.get("unchanged"):
            stubs_seen += 1
            user = {"role": "user", "content": result["note"]}
            # The message that carried the earlier content must still be sent on the next call.
            sent = trim_conversation(conversation + [assistant, user], max_turns=max_turns)
            assert any(m is delivered[path] for m in sent), f"stale stub at turn {turn}"
        else:
            if path in delivered:
                misses_after_window += 1
            user = {"role": "user", "content": "result"}
            delivered[path] = user
        conversation.extend([assistant, user])
        ledger.commit(len(conversation) - 1)
    assert stubs_seen > 0
    assert misses_after_window > 0
