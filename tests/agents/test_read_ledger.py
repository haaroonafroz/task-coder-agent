"""Read deduplication ledger: only reuse results still inside the context window."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.agents.read_ledger import ReadLedger
from src.agents.utils import begin_tool_exchange, trim_conversation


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
    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 10, "x\n")
    first = begin_tool_exchange(history, "read", 16)
    assert ledger.observe(read, first) is read
    first[-1]["content"] = read["content"]
    second = ledger.observe(read, begin_tool_exchange(history, "repeat", 16))
    assert second["unchanged"] is True
    assert "Content not repeated" in second["note"]
    assert "content" not in second


def test_changed_content_and_different_range_are_misses() -> None:
    for other in (_read("a.py", 1, 5, "y\n"), _read("a.py", 1, 6, "x\n")):
        ledger = ReadLedger()
        history = [{"role": "user", "content": "brief"}]
        ledger.observe(_read("a.py", 1, 5, "x\n"), begin_tool_exchange(history, "read", 16))
        assert ledger.observe(other, begin_tool_exchange(history, "repeat", 16)) is other


def test_same_batch_duplicate_is_a_hit_even_with_tiny_window() -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 5, "z\n")
    window = begin_tool_exchange(history, "batch", 1)
    assert ledger.observe(read, window) is read
    assert ledger.observe(read, window)["unchanged"] is True
    window[-1]["content"] = "z\nUnchanged"
    assert trim_conversation(history, 1)[-1] is window[-1]


def test_eviction_by_incoming_pair_resends_source_then_reuses_new_copy() -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 5, "z\n")
    first = begin_tool_exchange(history, "read", 6)
    ledger.observe(read, first)
    first[-1]["content"] = read["content"]
    history.extend(_exchange("unrelated"))
    # Before the new pair arrives, the source is still visible.
    assert trim_conversation(history, 6)[2] is first[-1]
    incoming = begin_tool_exchange(history, "repeat", 6)
    assert all(m is not first[-1] for m in incoming)
    assert ledger.observe(read, incoming) is read
    incoming[-1]["content"] = read["content"]
    assert ledger.observe(read, begin_tool_exchange(history, "again", 6))["unchanged"]


def test_replacing_equal_message_at_same_index_invalidates_read() -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 1, "x")
    window = begin_tool_exchange(history, "read", 16)
    ledger.observe(read, window)
    window[-1]["content"] = "x"
    history[-1] = dict(window[-1])
    assert ledger.observe(read, begin_tool_exchange(history, "repeat", 16)) is read


def test_failed_and_unchanged_results_pass_through() -> None:
    ledger = ReadLedger()
    window = [{"role": "user"}]
    failed = {"success": False, "error": "nope"}
    assert ledger.observe(failed, window) is failed
    stub = {"success": True, "unchanged": True, "note": "n"}
    assert ledger.observe(stub, window) is stub


def test_disabled_ledger_is_passthrough() -> None:
    ledger = ReadLedger(enabled=False)
    result = _read("a.py", 1, 3, "x\n")
    window = [{"role": "user"}]
    assert ledger.observe(result, window) is result
    assert ledger.observe(result, window) is result


def test_prefetched_read_stays_visible_only_with_original_brief() -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "prefetched"}]
    read = _read("a.py", 1, 5, "prefetched")
    ledger.observe(read, history)
    history.extend(_exchange("unrelated"))
    assert ledger.observe(read, begin_tool_exchange(history, "read", 3))["unchanged"]
    history[0] = {"role": "user", "content": "new brief"}
    assert ledger.observe(read, begin_tool_exchange(history, "repeat", 3)) is read


@pytest.mark.parametrize("limit", [1, 2, 15, 16, 40])
def test_hits_only_when_message_is_still_sent_by_trim(limit) -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "prompt"}]
    delivered = {}
    for turn in range(60):
        if turn % 7 == 6:
            history.append({"role": "user", "content": "Retry"})
        path = f"{(turn // 2) % 4}.py"
        window = begin_tool_exchange(history, f"call {turn}", limit)
        result = ledger.observe(_read(path, 1, 1, path), window)
        window[-1]["content"] = result.get("note", path)
        sent = trim_conversation(history, limit)
        visible = any(message is delivered.get(path) for message in sent)
        assert bool(result.get("unchanged")) == visible
        if not visible:
            delivered[path] = window[-1]


def _exchange(label: str) -> list[dict]:
    return [
        {"role": "assistant", "content": f"request {label}"},
        {"role": "user", "content": f"result {label}"},
    ]


@pytest.mark.parametrize("limit, pairs", [(1, 1), (2, 1), (15, 7), (16, 7), (40, 19)])
def test_trim_preserves_brief_and_recent_whole_exchanges(limit, pairs) -> None:
    history = [{"role": "user", "content": "brief"}]
    for i in range(24):
        history.extend(_exchange(str(i)))
    original = history.copy()
    window = trim_conversation(history, limit)
    expected = [original[0], *original[-2 * pairs:]]
    assert len(window) == len(expected)
    assert all(actual is wanted for actual, wanted in zip(window, expected))
    assert history == original
    assert trim_conversation(window, limit) == window


def test_trim_17_messages_drops_both_halves_of_oldest_exchange() -> None:
    brief = {"role": "user", "content": "brief"}
    history = [brief]
    for i in range(8):
        history.extend(_exchange(str(i)))
    assert len(history) == 17
    assert trim_conversation(history, 16) == [brief, *history[3:]]


def test_trim_handles_standalone_retry_invalid_json_and_batched_feedback() -> None:
    brief = {"role": "user", "content": "brief"}
    retry = {"role": "user", "content": "Validator rejected the last attempt"}
    invalid = [{"role": "assistant", "content": "{"}, {"role": "user", "content": "Invalid JSON"}]
    batch = [
        {"role": "assistant", "content": '{"calls":[{"tool":"read_file"},{"tool":"read_symbol"}]}'},
        {"role": "user", "content": "first result\nsecond result"},
    ]
    history = [brief, *_exchange("old"), retry]
    assert trim_conversation(history, 1) == [brief, retry]
    assert trim_conversation(history, 3) == [brief, retry]
    history.extend(invalid + batch)
    assert trim_conversation(history, 6) == [brief, retry, *invalid, *batch]
    assert trim_conversation(history, 5) == [brief, *invalid, *batch]
    assert trim_conversation(history, 4) == [brief, *batch]
    assert trim_conversation([], 1) == []
    assert trim_conversation([brief], 1) == [brief]


def test_reviewer_resends_evicted_read_once_in_batch(monkeypatch, tmp_path) -> None:
    from src.agents import code_review
    from src.settings import ProviderConfig

    settings = code_review.get_settings()
    runtime = settings.runtime
    provider = ProviderConfig(
        id="local", base_url="http://test/v1", adapter="llamacpp_qwen",
        model="small", context_length=8192,
    )
    monkeypatch.setattr(settings.llm, "providers", [provider])
    monkeypatch.setattr(settings.roles.reviewer, "max_tokens", 1536)
    monkeypatch.setattr(runtime, "max_review_tool_calls", 12)
    monkeypatch.setattr(runtime.context, "read_file_dedupe", True)
    monkeypatch.setattr(runtime.context, "text_tool_results", True)
    read = {"tool": "read_file", "args": {"file_path": "a.py"}}
    diff = '{"tool":"git_diff","args":{}}'
    replies = iter([
        json.dumps(read),
        *([diff] * 6),
        json.dumps({"calls": [read, read]}),
        json.dumps(read),
        '{"action":"review","report":{"verdict":"clean","summary":"OK","scope":"a.py","findings":[]}}',
    ])
    prompts = []

    # Exercise the actual CM05 budget check with 400 tokens per wire message.
    client = MagicMock()
    probe = client.with_options.return_value
    probe.post.side_effect = lambda path, **kw: {"input_tokens": 400 * len(kw["body"]["messages"])}

    def stream(**kwargs):
        assert len(kwargs["messages"]) * 400 <= 6400
        prompts.append(kwargs["messages"][1:])  # Exclude the system message.
        return [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=next(replies)))])]

    client.chat.completions.create.side_effect = stream

    def dispatch(name, args):
        if name == "read_file":
            return _read("a.py", 1, 1, "unique_source = 42\n")
        return {"success": True, "diff": ""}

    monkeypatch.setattr(code_review, "build_workspace_orientation", lambda *args: "tree")
    monkeypatch.setattr("src.llm_client._build_client", lambda cfg: client)
    monkeypatch.setattr(code_review, "dispatch", dispatch)
    code_review.run_code_review(user_request="Review a.py", workspace_root=tmp_path, model="auto")

    before, after, appended = prompts[-3:]
    assert len(before) == 15 and len(after) == 13
    assert after[0] == before[0] and "Review a.py" in after[0]["content"]
    assert appended[:-2] == after
    assert "Content not repeated" in appended[-1]["content"]
    assert "unique_source = 42" in before[2]["content"]
    assert after[1] == {"role": "assistant", "content": diff}
    assert after[-1]["content"].count("unique_source = 42") == 1
    assert after[-1]["content"].count("Content not repeated") == 1


def test_cut_recounts_restored_blocks_and_preserves_retry_and_final_instruction():
    from src.prompt_budget import PromptBudget
    from src.prompt_history import fit_history

    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 1, "raw source")
    for i in range(4):
        if i == 3:
            history.append({"role": "user", "content": "validator instructions"})
        feedback = begin_tool_exchange(history, str(i))[-1]
        if i != 1:
            result = ledger.observe(read, history)
            feedback.blocks.append("stub" if result.get("unchanged") else "redacted source")
        else:
            feedback.blocks.append("other")
        feedback.finish(prefix="note: ", suffix=" (continue)")
    history.append({"role": "user", "content": "answer now"})
    candidates = []

    def measure(messages):
        candidates.append(messages)
        return PromptBudget(1024, "provider", len(messages) * 100, "test", False, 256)

    original = json.dumps(history)
    kept, budget = fit_history(history, measure(history), measure)
    assert budget.prompt_tokens <= budget.prompt_limit
    assert len(candidates) <= 5
    assert all("redacted source" in json.dumps(candidate) for candidate in candidates)
    assert [m["content"] for m in kept] == [
        "brief", "validator instructions", "3", "note: redacted source (continue)", "answer now",
    ]
    assert json.dumps(history) == original
    assert "raw source" not in json.dumps(kept)


def test_uneven_exchanges_leave_space_after_one_persistent_cut():
    from src.prompt_budget import PromptBudget
    from src.prompt_history import fit_history

    def measure(messages):
        size = sum(len(m["content"]) for m in messages)
        return PromptBudget(1512, "provider", size, "test", False, 256)

    history = [{"role": "user", "content": "brief"}]
    for size in [4, 4, 100, 100, 200, 200, 200, 182]:
        history.extend([{"role": "assistant", "content": "?"}, {"role": "user", "content": "x" * size}])
    initial = measure(history)
    assert initial.prompt_tokens > initial.prompt_limit
    kept, budget = fit_history(history, initial, measure)
    assert kept == [history[0], *history[9:]]
    assert budget.prompt_limit - budget.prompt_tokens >= 100
    extended = kept + _exchange("again")
    assert fit_history(extended, measure(extended), measure)[0] is extended
