"""Tests for the worker wire protocol: batched calls + failure fingerprints."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agents.worker import _extract_tool_calls, MAX_BATCH_CALLS
from src.agents.utils import failure_signature


# ---------------------------------------------------------------------------
# Batch extraction
# ---------------------------------------------------------------------------

def test_single_tool_call_normalized_to_list() -> None:
    calls, error, note = _extract_tool_calls(
        {"tool": "read_file", "args": {"file_path": "a.py"}, "reasoning": "r"}
    )
    assert error is None
    assert len(calls) == 1
    assert calls[0]["tool"] == "read_file"


def test_batch_calls_accepted() -> None:
    calls, error, note = _extract_tool_calls({"calls": [
        {"tool": "read_file", "args": {"file_path": "a.py"}},
        {"tool": "read_file", "args": {"file_path": "b.py"}},
    ]})
    assert error is None
    assert len(calls) == 2
    assert note is None


def test_batch_truncated_at_max_with_note() -> None:
    calls, error, note = _extract_tool_calls({"calls": [
        {"tool": "read_file", "args": {}}
        for _ in range(MAX_BATCH_CALLS + 2)
    ]})
    assert error is None
    assert len(calls) == MAX_BATCH_CALLS
    assert note is not None and "truncated" in note


def test_non_dict_batch_entries_filtered() -> None:
    calls, error, _ = _extract_tool_calls({"calls": ["garbage", {"tool": "read_file", "args": {}}]})
    assert error is None
    assert len(calls) == 1


def test_empty_batch_is_error() -> None:
    calls, error, _ = _extract_tool_calls({"calls": ["garbage"]})
    assert calls == []
    assert error is not None


def test_missing_tool_key_is_error() -> None:
    calls, error, _ = _extract_tool_calls({"something": "else"})
    assert calls == []
    assert error is not None and "tool" in error


# ---------------------------------------------------------------------------
# Failure signatures
# ---------------------------------------------------------------------------

def test_same_failure_maps_to_same_signature() -> None:
    sig_a = failure_signature(
        "M3", "python -m pytest tests/test_snake.py -v",
        "FAILED tests/test_snake.py::test_move - assert (11, 7) == (9, 7)",
        1,
    )
    sig_b = failure_signature(
        "M3", "python -m pytest tests/test_snake.py -v",
        "FAILED tests/test_snake.py::test_move - assert (12, 8) == (10, 8)",
        1,
    )
    # Same error line modulo digits → same fingerprint
    assert sig_a == sig_b


def test_different_command_maps_to_different_signature() -> None:
    sig_a = failure_signature("M3", "python -m pytest tests/a.py -v", "error: boom", 1)
    sig_b = failure_signature("M3", "python -m pytest tests/b.py -v", "error: boom", 1)
    assert sig_a != sig_b


def test_different_returncode_maps_to_different_signature() -> None:
    sig_a = failure_signature("M3", "cmd", "error: boom", 1)
    sig_b = failure_signature("M3", "cmd", "error: boom", 127)
    assert sig_a != sig_b


@pytest.mark.parametrize("role", ["worker", "hotfix"])
@pytest.mark.parametrize("change", ["unchanged", "edit", "trim", "milestone", "workspace", "agent", "fresh"])
def test_retry_visibility_is_local_to_the_original_conversation(tmp_path, monkeypatch, role, change):
    from src.agents import hotfix, worker
    from src.tools import file_ops, paths

    root = tmp_path / "workspace"
    root.mkdir()
    original = "a = 1\n" * 100
    (root / "app.py").write_text(original)
    paths.set_workspace_root(root)
    file_ops.begin_milestone_write_policy(["app.py"])
    actions = [
        '{"tool":"read_file","args":{"file_path":"app.py","offset":1,"limit":5}}',
        '{"status":"complete","summary":"ok"}',
    ]
    replies = iter(actions * 2)
    prompts = []

    def llm(**kwargs):
        prompts.append(kwargs["messages"][-1]["content"])
        return SimpleNamespace(text=next(replies))

    monkeypatch.setattr(worker, "call_llm", llm)
    args = dict(
        milestone={"id": "M1", "target_files": ["app.py"], "validation_profile": "structural"},
        plan={"title": "Check app.py"}, curated_tools_md="", model="auto",
        memory=None, initial_tool_names={"read_file"},
    )
    runners = {"worker": worker.run_worker, "hotfix": hotfix.run_hotfix}
    try:
        first = runners[role](**args, retry_count=0, error_feedback=None)
        assert first["status"] == "complete" and "a = 1" in prompts[1]
        previous = first["conversation"]
        if change == "edit":
            (root / "app.py").write_text(original.replace("a = 1", "a = 2"))
        elif change == "trim":
            previous = previous[:1]
        elif change == "milestone":
            args["milestone"] = dict(args["milestone"], id="M2")
        elif change == "workspace":
            other = tmp_path / "other"
            other.mkdir()
            (other / "app.py").write_text(original)
            paths.set_workspace_root(other)
        elif change == "agent":
            role = "hotfix" if role == "worker" else "worker"
        elif change == "fresh":
            previous = None

        file_ops.begin_milestone_write_policy(["app.py"])
        assert not file_ops.write_file("app.py", "replacement")["success"]
        second = runners[role](**args, retry_count=1, prior_conversation=previous,
                               error_feedback="Check again")
        assert second["status"] == "complete"
        if change == "unchanged":
            assert "Content not repeated" in prompts[3] and "a = 1" not in prompts[3]
        else:
            assert "Content not repeated" not in prompts[3]
            assert ("a = 2" if change == "edit" else "a = 1") in prompts[3]
        assert file_ops.write_file("app.py", "replacement")["success"]
    finally:
        file_ops.clear_milestone_write_policy()
        paths.reset_workspace_root()
