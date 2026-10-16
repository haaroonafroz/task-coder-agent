"""Tests for the decision-model layer (src/decision).

No network: the backend is replaced by a fake, settings are patched per test.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.decision import context as decision_context
from src.decision import service
from src.decision.backends.openai_decisions import (
    OpenAIDecisionsBackend,
    parse_answers,
    to_api_question,
)
from src.decision.nodes import NODES, NodeSpec, _choice
from src.settings.schema import DecisionNodeSettings, DecisionSettings

HITL_PAUSE_TYPES = {
    "plan_approval",
    "review_fix",
    "fix_followup",
    "fix_unverified",
    "hotfix_followup",
}


class FakeEmitter:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []

    def emit(self, name: str, **payload: Any) -> None:
        self.events.append((name, payload))


class FakeBackend:
    def __init__(self, answers: dict[str, Any] | None = None, error: Exception | None = None):
        self.answers = answers or {}
        self.error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def predict(self, input_text: str, questions: dict[str, dict[str, Any]]):
        self.calls.append((input_text, questions))
        if self.error is not None:
            raise self.error
        return self.answers


def _answer(choice: str, probs: dict[str, float], confidence: float = 0.9) -> dict[str, Any]:
    return {"choice": choice, "probs": probs, "confidence": confidence}


@pytest.fixture
def configure(monkeypatch, tmp_path):
    """Return a helper that sets decision settings and installs a fake backend."""

    def _configure(
        *,
        enabled: bool = True,
        mode: str = "active",
        node: str,
        threshold: float | None = None,
        gate_metric: str = "probability",
        allow_external: bool = False,
        backend: FakeBackend | None = None,
    ) -> FakeBackend:
        decision = DecisionSettings(
            enabled=enabled,
            allow_external_workspaces=allow_external,
            nodes={
                node: DecisionNodeSettings(
                    mode=mode, threshold=threshold, gate_metric=gate_metric
                )
            },
        )
        fake_settings = SimpleNamespace(decision=decision)
        monkeypatch.setattr(service, "get_settings", lambda: fake_settings)
        fake = backend or FakeBackend()
        monkeypatch.setattr(service, "_build_backend", lambda _settings: fake)
        return fake

    return _configure


@pytest.fixture
def run(tmp_path):
    """Activate a decision run rooted at tmp_path; yields (session_root, emitter)."""
    emitter = FakeEmitter()
    token = service.activate_run(session_root=tmp_path, emitter=emitter, external_workspace=False)
    try:
        yield tmp_path, emitter
    finally:
        service.deactivate_run(token)


def _log_rows(root: Path) -> list[dict[str, Any]]:
    path = root / service.LOG_FILENAME
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def test_off_when_globally_disabled_logs_nothing(configure, run):
    root, emitter = run
    backend = configure(enabled=False, node="route")
    result = service.decide("route", {"request": "x"})
    assert result.mode == "off"
    assert result.acted is False
    assert backend.calls == []
    assert _log_rows(root) == []
    assert emitter.events == []


def test_off_when_no_run_is_active(configure):
    backend = configure(node="route")
    result = service.decide("route", {"request": "x"})
    assert result.mode == "off"
    assert backend.calls == []


def test_off_node_returns_without_calling_backend(configure, run):
    root, _ = run
    backend = configure(mode="off", node="route")
    result = service.decide("route", {"request": "x"})
    assert result.mode == "off"
    assert backend.calls == []
    assert _log_rows(root) == []


def test_shadow_logs_but_never_acts(configure, run):
    root, _ = run
    backend = configure(
        mode="shadow",
        node="route",
        backend=FakeBackend({"route": _answer("mission", {"mission": 0.99, "hotfix": 0.01})}),
    )
    result = service.decide("route", {"request": "add auth"})
    assert backend.calls, "shadow mode must still query the model"
    assert result.label == "mission"
    assert result.acted is False
    rows = _log_rows(root)
    assert len(rows) == 1
    assert rows[0]["phase"] == "model"
    assert rows[0]["acted"] is False
    assert rows[0]["model_label"] == "mission"


def test_active_acts_when_label_allowed_and_confident(configure, run):
    configure(
        mode="active",
        node="route",
        backend=FakeBackend({"route": _answer("mission", {"mission": 0.97, "hotfix": 0.03})}),
    )
    result = service.decide("route", {"request": "add auth"})
    assert result.acted is True
    assert result.label == "mission"


def test_active_abstains_below_threshold(configure, run):
    configure(
        mode="active",
        node="route",
        backend=FakeBackend({"route": _answer("mission", {"mission": 0.6, "hotfix": 0.4})}),
    )
    result = service.decide("route", {"request": "add auth"})
    assert result.acted is False


def test_active_threshold_override_is_respected(configure, run):
    configure(
        mode="active",
        node="route",
        threshold=0.5,
        backend=FakeBackend({"route": _answer("mission", {"mission": 0.6, "hotfix": 0.4})}),
    )
    result = service.decide("route", {"request": "add auth"})
    assert result.acted is True


def test_active_abstains_for_label_outside_act_alone(configure, run):
    # route may act on mission/review only; hotfix stays with the legacy triage.
    configure(
        mode="active",
        node="route",
        backend=FakeBackend({"route": _answer("hotfix", {"hotfix": 0.99, "mission": 0.01})}),
    )
    result = service.decide("route", {"request": "fix typo"})
    assert result.label == "hotfix"
    assert result.acted is False


def test_gate_metric_confidence_uses_confidence_not_probability(configure, run):
    configure(
        mode="active",
        node="route",
        gate_metric="confidence",
        backend=FakeBackend(
            {"route": _answer("mission", {"mission": 0.5, "hotfix": 0.5}, confidence=0.95)}
        ),
    )
    result = service.decide("route", {"request": "add auth"})
    assert result.gate == pytest.approx(0.95)
    assert result.acted is True


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------


def test_fix_verify_needs_rework_guard_requires_deterministic_failure(configure, run):
    answers = {"verdict": _answer("NEEDS_REWORK", {"NEEDS_REWORK": 0.99, "VERIFIED": 0.01})}
    configure(mode="active", node="fix_verify", backend=FakeBackend(answers))
    blocked = service.decide(
        "fix_verify", {"deterministic_failures": 0, "criteria": "x"}
    )
    assert blocked.acted is False

    configure(mode="active", node="fix_verify", backend=FakeBackend(answers))
    allowed = service.decide(
        "fix_verify", {"deterministic_failures": 2, "criteria": "x"}
    )
    assert allowed.acted is True


def test_explore_guard_blocks_light_on_empty_workspace(configure, run):
    answers = {"explore": _answer("light", {"light": 0.99, "none": 0.01})}
    configure(mode="active", node="explore_mode", backend=FakeBackend(answers))
    result = service.decide("explore_mode", {"has_meaningful_code": False})
    assert result.acted is False

    configure(mode="active", node="explore_mode", backend=FakeBackend(answers))
    result = service.decide("explore_mode", {"has_meaningful_code": True})
    assert result.acted is True


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_backend_exception_is_recorded_not_raised(configure, run):
    root, _ = run
    configure(
        mode="active",
        node="route",
        backend=FakeBackend(error=RuntimeError("boom")),
    )
    result = service.decide("route", {"request": "x"})
    assert result.acted is False
    assert "RuntimeError" in result.error
    rows = _log_rows(root)
    assert rows[0]["error"].startswith("RuntimeError")


def test_refusal_abstains(configure, run):
    configure(mode="active", node="route", backend=FakeBackend({"route": None}))
    result = service.decide("route", {"request": "x"})
    assert result.acted is False
    assert result.label is None


def test_external_workspace_blocked_by_default(configure, run):
    root, _ = run
    backend = configure(mode="active", node="route", allow_external=False)
    token = service.activate_run(session_root=root, emitter=FakeEmitter(), external_workspace=True)
    try:
        result = service.decide("route", {"request": "x"})
    finally:
        service.deactivate_run(token)
    assert result.acted is False
    assert result.error == "external_workspace_not_allowed"
    assert backend.calls == []


# ---------------------------------------------------------------------------
# Logging and finalize
# ---------------------------------------------------------------------------


def test_model_row_emits_telemetry_event(configure, run):
    _, emitter = run
    configure(
        mode="shadow",
        node="route",
        backend=FakeBackend({"route": _answer("mission", {"mission": 0.9, "hotfix": 0.1})}),
    )
    service.decide("route", {"request": "x"})
    names = [name for name, _ in emitter.events]
    assert "decision.made" in names


def test_finalize_writes_outcome_row_with_legacy_label(configure, run):
    root, _ = run
    configure(
        mode="shadow",
        node="route",
        backend=FakeBackend({"route": _answer("mission", {"mission": 0.9, "hotfix": 0.1})}),
    )
    result = service.decide("route", {"request": "x"})
    service.finalize(result, legacy_label="hotfix")
    rows = _log_rows(root)
    outcome = rows[-1]
    assert outcome["phase"] == "outcome"
    assert outcome["legacy_label"] == "hotfix"
    assert outcome["model_label"] == "mission"
    assert outcome["final_label"] == "hotfix"
    assert outcome["agreed"] is False


def test_finalize_when_acted_records_skipped_legacy_path(configure, run):
    root, _ = run
    configure(
        mode="active",
        node="route",
        backend=FakeBackend({"route": _answer("mission", {"mission": 0.99, "hotfix": 0.01})}),
    )
    result = service.decide("route", {"request": "x"})
    service.finalize(result, legacy_label=None)
    outcome = _log_rows(root)[-1]
    assert outcome["acted"] is True
    assert outcome["legacy_skipped"] is True
    assert outcome["final_label"] == "mission"


def test_finalize_is_noop_when_off(configure, run):
    root, _ = run
    configure(enabled=False, node="route")
    result = service.decide("route", {"request": "x"})
    service.finalize(result, legacy_label="mission")
    assert _log_rows(root) == []


# ---------------------------------------------------------------------------
# Backend wire format
# ---------------------------------------------------------------------------


def test_parse_answers_choice_probabilities_and_refusal():
    raw = {
        "answers": [
            {
                "name": "route",
                "type": "choice",
                "choice": "mission",
                "probabilities": [
                    {"value": "mission", "probability": 0.8},
                    {"value": "hotfix", "probability": 0.2},
                ],
                "confidence": 0.7,
            },
            {"name": "risk", "type": "choice", "refusal": "no"},
            {"name": "bad", "type": "predicate", "choice": "yes"},
        ]
    }
    answers = parse_answers(raw)
    assert answers["route"]["choice"] == "mission"
    assert answers["route"]["probs"] == {"mission": 0.8, "hotfix": 0.2}
    assert answers["route"]["confidence"] == pytest.approx(0.7)
    assert answers["risk"] is None
    assert answers["bad"] is None


def test_parse_answers_tolerates_garbage():
    assert parse_answers(None) == {}
    assert parse_answers("nope") == {}
    assert parse_answers({"answers": [{"no_name": True}]}) == {}


def test_to_api_question_shape():
    question = to_api_question("route", NODES["route"].questions["route"])
    assert question["type"] == "choice"
    assert question["name"] == "route"
    values = {c["value"] for c in question["choices"]}
    assert values == set(NODES["route"].labels)
    assert all("description" in c for c in question["choices"])


def test_backend_posts_expected_body(monkeypatch):
    backend = OpenAIDecisionsBackend(
        api_key="sk-test", base_url="https://api.openai.com/v1", model="gpt-6-luna", timeout_s=3
    )
    captured: dict[str, Any] = {}

    def fake_post(path, *, body, cast_to, **_kwargs):
        captured["path"] = path
        captured["body"] = body
        return {"answers": []}

    monkeypatch.setattr(backend._client, "post", fake_post)
    backend.predict("request: x", NODES["route"].questions)
    assert captured["path"] == "/decisions"
    assert captured["body"]["model"] == "gpt-6-luna"
    assert captured["body"]["input"] == "request: x"
    assert captured["body"]["questions"][0]["name"] == "route"


# ---------------------------------------------------------------------------
# Node registry invariants
# ---------------------------------------------------------------------------


def test_nodes_never_touch_hitl_pause_types():
    assert HITL_PAUSE_TYPES.isdisjoint(NODES.keys())
    for spec in NODES.values():
        assert spec.act_alone <= set(spec.labels)


def test_node_spec_rejects_act_label_outside_criteria():
    with pytest.raises(ValueError):
        NodeSpec(
            name="bad",
            primary="q",
            act_alone=frozenset({"nope"}),
            questions={"q": _choice("pick", {"a": "x", "b": "y"})},
        )


def test_render_state_is_bounded():
    text = decision_context.render_state({"big": "x" * 100_000})
    assert len(text) <= decision_context.MAX_INPUT_CHARS + 200


def test_retry_state_has_expected_fields():
    state = decision_context.retry_state(
        retry_number=1,
        max_retries=3,
        error_summary="AssertionError: boom",
        files_modified=2,
        tool_calls=5,
        returncode=1,
        previous_returncode=1,
    )
    assert state["attempt"] == "1/3"
    assert state["returncode"] == 1
    assert state["previous_returncode"] == 1
    assert "same_failure_as_previous_attempt" not in state
