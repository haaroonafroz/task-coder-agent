"""Read deduplication ledger: only reuse results still inside the context window."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.agents.read_ledger import ReadLedger
from src.prompt_history import ReadBrief, ToolFeedback
from src.tools.file_ops import FileRead
from src.agents.utils import begin_tool_exchange, trim_conversation


def _read(path: str, start: int, end: int, content: str) -> dict:
    return FileRead({
        "success": True,
        "content": content,
        "start_line": start,
        "end_line": end,
        "total_lines": 100,
        "workspace_relative_path": path,
        "path": "/abs/" + path,
        "cwd": "/abs",
    }, version=hashlib.sha256(content.encode()).hexdigest())


def test_repeat_within_window_is_unchanged() -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 1, "x\n")
    first = begin_tool_exchange(history, "read", 16)
    assert ledger.append("read_file", read, first)["new_lines"] == 1
    first[-1].finish()
    second = ledger.append("read_file", read, begin_tool_exchange(history, "repeat", 16))
    assert second["unchanged"] is True
    assert "Content not repeated" in history[-1].blocks[0]
    assert "content" not in second


def test_changed_content_and_different_range_are_misses() -> None:
    for other in (_read("a.py", 1, 1, "y\n"), _read("a.py", 2, 2, "x\n")):
        ledger = ReadLedger()
        history = [{"role": "user", "content": "brief"}]
        ledger.append("read_file", _read("a.py", 1, 1, "x\n"), begin_tool_exchange(history, "read", 16))
        assert ledger.append("read_file", other, begin_tool_exchange(history, "repeat", 16))["new_lines"] == 1


def test_same_batch_duplicate_is_a_hit_even_with_tiny_window() -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 1, "z\n")
    window = begin_tool_exchange(history, "batch", 1)
    assert ledger.append("read_file", read, window)["new_lines"] == 1
    assert ledger.append("read_file", read, window)["unchanged"] is True
    window[-1].finish()
    assert trim_conversation(history, 1)[-1] is window[-1]


def test_eviction_by_incoming_pair_resends_source_then_reuses_new_copy() -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 1, "z\n")
    first = begin_tool_exchange(history, "read", 6)
    ledger.append("read_file", read, first)
    first[-1].finish()
    history.extend(_exchange("unrelated"))
    # Before the new pair arrives, the source is still visible.
    assert trim_conversation(history, 6)[2] is first[-1]
    incoming = begin_tool_exchange(history, "repeat", 6)
    assert all(m is not first[-1] for m in incoming)
    assert ledger.append("read_file", read, incoming)["new_lines"] == 1
    incoming[-1].finish()
    assert ledger.append("read_file", read, begin_tool_exchange(history, "again", 6))["unchanged"]


def test_replacing_equal_message_at_same_index_invalidates_read() -> None:
    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    read = _read("a.py", 1, 1, "x")
    window = begin_tool_exchange(history, "read", 16)
    ledger.append("read_file", read, window)
    window[-1]["content"] = "x"
    history[-1] = dict(window[-1])
    assert ledger.append("read_file", read, begin_tool_exchange(history, "repeat", 16))["new_lines"] == 1


def test_failed_and_unchanged_results_pass_through() -> None:
    ledger = ReadLedger()
    window = [ToolFeedback()]
    failed = {"success": False, "error": "nope"}
    assert ledger.append("read_file", failed, window) is failed
    stub = {"success": True, "unchanged": True, "note": "n"}
    assert ledger.append("read_file", stub, window) is stub


def test_disabled_ledger_is_passthrough() -> None:
    ledger = ReadLedger(enabled=False)
    result = _read("a.py", 1, 1, "x\n")
    window = [ToolFeedback()]
    assert ledger.append("read_file", result, window)["new_lines"] == 1
    assert ledger.append("read_file", result, window)["new_lines"] == 1


def test_prefetched_read_stays_visible_only_with_original_brief() -> None:
    ledger = ReadLedger()
    history = [ReadBrief(("workspace", "worker", "M1"))]
    history[0]["content"] = "prefetched"
    read = _read("a.py", 1, 1, "prefetched")
    ledger.record_prefetch(read, history[0])
    history.extend(_exchange("unrelated"))
    assert ledger.append("read_file", read, begin_tool_exchange(history, "read", 3))["unchanged"]
    history[0] = {"role": "user", "content": "new brief"}
    assert ledger.append("read_file", read, begin_tool_exchange(history, "repeat", 3))["new_lines"] == 1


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
        result = ledger.append("read_file", _read(path, 1, 1, path), window)
        window[-1].finish()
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
    read = _read("a.py", 1, 2, "safe source\npassword=hidden")
    for i in range(4):
        if i == 3:
            history.append({"role": "user", "content": "validator instructions"})
        feedback = begin_tool_exchange(history, str(i))[-1]
        if i != 1:
            ledger.append("read_file", read, history, mask=True)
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
    assert all("safe source" in json.dumps(candidate) for candidate in candidates)
    assert [m["content"] for m in kept[:-2]] == ["brief", "validator instructions", "3"]
    assert kept[-1]["content"] == "answer now"
    assert kept[-2]["content"].startswith("note: ") and kept[-2]["content"].endswith(" (continue)")
    assert "[REDACTED]" in kept[-2]["content"]
    assert json.dumps(history) == original
    assert "hidden" not in json.dumps(kept)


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


@pytest.fixture
def workspace(tmp_path):
    from src.tools import file_ops, paths

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "a.py").write_text("".join(f"row_{n:03} = {n}\n" for n in range(1, 121)))
    paths.set_workspace_root(root)
    file_ops.begin_milestone_write_policy(["a.py"])
    try:
        yield root
    finally:
        file_ops.clear_milestone_write_policy()
        paths.reset_workspace_root()


def test_overlap_union_and_diagnostics_do_not_repeat_source(workspace):
    from src.agents.tool_diagnostics import event_diagnostics
    from src.tools import dispatch
    from src.tools.tool_contracts import validate_tool_call

    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    (workspace / "alias.py").symlink_to(workspace / "a.py")

    def read(start, end, **kwargs):
        args = {"file_path": "alias.py" if start == 61 else "a.py",
                "offset": start, "limit": end - start + 1, **kwargs}
        assert validate_tool_call("read_file", args) is None
        return ledger.append("read_file", dispatch("read_file", args), history)

    begin_tool_exchange(history, "batch")
    assert read(1, 80)["new_lines"] == 80
    assert read(10, 29)["unchanged"]
    stats = read(61, 100)
    block = history[-1].blocks[-1]
    assert "L61-80" in block and "L81-100 of 120" in block
    assert "row_080" not in block and "row_081" in block and "row_100" in block
    diagnostics = event_diagnostics("read_file", {}, stats, 0)
    assert diagnostics["new_lines"] == diagnostics["visible_lines"] == 20
    assert "row_" not in json.dumps(diagnostics) and diagnostics["next_offset"] == 101
    history[-1].finish()
    begin_tool_exchange(history, "union")
    assert read(1, 100)["unchanged"]
    assert read(1, 100, fresh=True)["new_lines"] == 100
    # Same size and unchanged requested slice, but a different file snapshot.
    path = workspace / "a.py"
    path.write_text(path.read_text().replace("row_120", "new_120"))
    assert read(10, 29)["new_lines"] == 20


def test_render_limit_uncertain_versions_and_new_conversations(workspace):
    from src.tools.file_ops import read_file

    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    begin_tool_exchange(history, "first")
    result = read_file("a.py", 1, 80)
    stats = ledger.append("read_file", result, history, limit=230)
    assert 0 < stats["new_lines"] < 80
    assert stats["next_offset"] == stats["new_lines"] + 1
    history[-1].finish()
    begin_tool_exchange(history, "repeat")
    assert ledger.append("read_file", read_file("a.py", stats["next_offset"], 1), history)["new_lines"] == 1
    assert ledger.append("read_file", read_file("a.py", 1, 1), history)["unchanged"]
    assert ledger.append("read_file", dict(result), history)["new_lines"] == 80
    assert ReadLedger().append("read_file", result, history)["new_lines"] == 80
    new = [{"role": "user", "content": "new brief"}]
    assert ledger.append("read_file", result, begin_tool_exchange(new, "new"))["new_lines"] == 80


def test_long_line_and_masked_source_are_never_suppressed(workspace):
    from src.tools.file_ops import read_file

    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]
    begin_tool_exchange(history, "batch")
    path = workspace / "a.py"
    path.write_text("x" * 8000 + "\nsecond\n")
    for _ in range(2):
        stats = ledger.append("read_file", read_file("a.py"), history)
        assert not stats.get("unchanged") and stats["new_lines"] == 0
    path.write_text("first\npassword=mysecret\nlast\n")
    for _ in range(2):
        stats = ledger.append("read_file", read_file("a.py"), history, mask=True)
        assert not stats.get("unchanged")
        assert "mysecret" not in history[-1].blocks[-1] and "[REDACTED]" in history[-1].blocks[-1]
    assert stats["visible_lines"] == 2 and stats["new_lines"] == 0


def test_cut_rechecks_each_dependency_after_truncated_overlap_restoration(workspace):
    from src.prompt_budget import PromptBudget
    from src.prompt_history import fit_history
    from src.tools.file_ops import read_file

    ledger = ReadLedger()
    history = [{"role": "user", "content": "brief"}]

    def read(offset, size, budget=4000):
        feedback = begin_tool_exchange(history, str(offset))[-1]
        stats = ledger.append("read_file", read_file("a.py", offset, size), history, limit=budget)
        feedback.finish()
        return stats

    read(1, 80)
    begin_tool_exchange(history, "old")[-1].finish()
    # The 20 missing lines fit together with the pointer. The full 40 do not.
    overlap = read(61, 40, 440)
    assert (overlap["visible_lines"], overlap["new_lines"]) == (20, 20)
    assert read(96, 5)["unchanged"]

    def measure(messages):
        return PromptBudget(1024, "provider", len(messages) * 100, "test", False, 168)

    kept, _ = fit_history(history, measure(history), measure)
    assert len(kept) == 5
    restored = kept[2]["content"]
    assert "row_061" in restored and "row_096" not in restored and len(restored) <= 440
    assert "row_096" in kept[4]["content"] and "row_100" in kept[4]["content"]
    assert "Content not repeated" in history[-1]["content"]  # Original is unchanged.
    history[:] = kept
    assert read(96, 5)["unchanged"]
    assert read(95, 1)["new_lines"] == 1
