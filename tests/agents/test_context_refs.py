"""Planning -> worker handoff pointers (context_refs)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.contracts import ReviewFinding, ReviewReport, hotfix_milestone_from_review
from src.agents.utils import sanitize_context_refs, validate_plan_payload
from src.agents.worker import _prefetch_context_refs, _worker_milestone_brief
from src.agents.read_ledger import ReadLedger
from src.settings import get_settings
from src.tools.paths import reset_workspace_root, set_workspace_root


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch):
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "routes.py").write_text(
        "".join(f"line_{i} = {i}\n" for i in range(1, 201)), encoding="utf-8"
    )
    (root / "secrets.json").write_text('{"k": 1}\n', encoding="utf-8")
    set_workspace_root(root)
    try:
        yield root
    finally:
        reset_workspace_root()


def test_sanitizer_keeps_valid_pointer_and_clamps(ws) -> None:
    refs = sanitize_context_refs([
        {"path": "src/routes.py", "lines": "40-88", "symbol": "create_user", "why": "endpoint"},
    ], ws)
    assert refs == [{"path": "src/routes.py", "start": 40, "end": 88,
                     "symbol": "create_user", "why": "endpoint"}]


def test_sanitizer_drops_missing_sensitive_and_outside_paths(ws) -> None:
    refs = sanitize_context_refs([
        {"path": "src/missing.py", "lines": "1-5"},
        {"path": "secrets.json", "lines": "1-1"},
        {"path": "../outside.py", "lines": "1-5"},
    ], ws)
    assert refs == []


def test_sanitizer_clamps_range_to_file_and_span(ws) -> None:
    refs = sanitize_context_refs([{"path": "src/routes.py", "lines": "190-900"}], ws)
    assert refs[0]["start"] == 190 and refs[0]["end"] == 200
    refs = sanitize_context_refs([{"path": "src/routes.py", "lines": "1-500"}], ws)
    assert refs[0]["end"] - refs[0]["start"] + 1 == 120


def test_single_line_expands_to_window(ws) -> None:
    refs = sanitize_context_refs([{"path": "src/routes.py", "lines": "10"}], ws)
    assert (refs[0]["start"], refs[0]["end"]) == (10, 50)


def test_sanitizer_dedupes_caps_and_survives_garbage(ws) -> None:
    many = [{"path": "src/routes.py", "lines": f"{i}-{i + 2}"} for i in range(1, 20)]
    assert len(sanitize_context_refs(many, ws)) == 6
    dup = [{"path": "src/routes.py", "lines": "5-9"}, {"path": "src/routes.py", "lines": "5-9"}]
    assert len(sanitize_context_refs(dup, ws)) == 1
    assert sanitize_context_refs("nope", ws) == []
    assert sanitize_context_refs([None, 3, {"path": None}], ws) == []


def test_validate_plan_accepts_context_refs(ws) -> None:
    plan = {"milestones": [{
        "id": "M1",
        "target_files": ["src/routes.py"],
        "acceptance_criteria": ["Endpoint exists"],
        "context_refs": [{"path": "src/routes.py", "lines": "1-5"}],
    }]}
    assert validate_plan_payload(plan) is None


def test_hotfix_milestone_takes_refs_from_evidence(ws) -> None:
    finding = ReviewFinding(
        severity="bug", confidence="high", title="Off-by-one",
        issue="wrong bound", evidence=["src/routes.py:120 bad bound"],
        affected_files=["src/routes.py"], fix_criteria=["bound fixed"],
    )
    report = ReviewReport(verdict="defects", summary="fix it", scope="user_request", findings=[finding])
    milestone = hotfix_milestone_from_review(report)
    assert milestone["context_refs"] == [
        {"path": "src/routes.py", "lines": "105-145", "why": "Off-by-one"},
    ]
    refs = sanitize_context_refs(milestone["context_refs"], ws)
    assert refs[0]["start"] == 105 and refs[0]["end"] == 145


def test_brief_lists_pointers_only_when_present(ws, monkeypatch) -> None:
    base = {"id": "M1", "target_files": ["src/routes.py"], "acceptance_criteria": ["ok"]}
    assert "Code located during planning" not in _worker_milestone_brief(base)
    with_refs = dict(base, context_refs=[{"path": "src/routes.py", "start": 40, "end": 88,
                                          "symbol": "create_user", "why": "endpoint"}])
    brief = _worker_milestone_brief(with_refs)
    assert "### Code located during planning" in brief
    assert "`src/routes.py` L40-88 (create_user): endpoint" in brief


def test_prefetch_reads_ranges_and_marks_visible(ws, monkeypatch) -> None:
    context = get_settings().runtime.context
    monkeypatch.setattr(context, "text_tool_results", True)
    refs = [{"path": "src/routes.py", "start": 3, "end": 5, "symbol": "", "why": ""}]
    ledger = ReadLedger(max_turns=16)
    markdown, count, chars = _prefetch_context_refs(refs, ledger, budget_chars=4000)
    assert count == 1
    assert "line_3 = 3" in markdown and "line_5 = 5" in markdown
    assert chars > 0
    # The prefetched content sits in the first message, so a later identical read is a hit.
    from src.tools import dispatch

    again = ledger.observe({}, dispatch("read_file", {"file_path": "src/routes.py", "offset": 3, "limit": 3}), 50)
    assert again.get("unchanged") is True


def test_prefetch_respects_budget(ws) -> None:
    refs = [
        {"path": "src/routes.py", "start": 1, "end": 60, "symbol": "", "why": ""},
        {"path": "src/routes.py", "start": 61, "end": 120, "symbol": "", "why": ""},
    ]
    _markdown, count, _chars = _prefetch_context_refs(refs, ReadLedger(16), budget_chars=600)
    assert count <= 1
