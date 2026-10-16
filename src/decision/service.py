"""Decision service: one ``decide()`` entry point shared by every node.

Modes (per node, see ``DecisionNodeSettings``):

- ``off``: nothing runs, nothing is logged.
- ``shadow``: the model answers and both answers are logged; the existing
  LLM/rule decision is always the one used.
- ``active``: the model's label is used only when it is in the node's
  ``act_alone`` set, passes the node guard, and clears the threshold. Otherwise
  the existing path runs unchanged.

``decide()`` never raises. Any backend or parsing failure is recorded and
treated as an abstention.

The run context (where to log, which emitter, whether the workspace is external)
is bound by the runtime with ``activate_run`` so call sites stay small.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.decision.context import render_state
from src.decision.backends.base import Answers, DecisionBackend
from src.decision.nodes import NODES
from src.settings import get_settings

LOG_FILENAME = "decisions.jsonl"


@dataclass
class DecisionRun:
    log_path: Path
    emitter: Any
    external_workspace: bool


@dataclass
class DecisionResult:
    decision_id: str
    node: str
    mode: str
    label: Optional[str] = None
    gate: Optional[float] = None
    confidence: Optional[float] = None
    probs: dict[str, float] = field(default_factory=dict)
    choices: dict[str, str] = field(default_factory=dict)  # every question's choice
    acted: bool = False
    error: str = ""
    latency_ms: float = 0.0
    _run: Optional[DecisionRun] = None

    @property
    def enabled(self) -> bool:
        return self.mode != "off"


_ACTIVE_RUN: ContextVar[Optional[DecisionRun]] = ContextVar("decision_run", default=None)


def activate_run(*, session_root: Path, emitter: Any, external_workspace: bool) -> Token:
    return _ACTIVE_RUN.set(
        DecisionRun(
            log_path=Path(session_root) / LOG_FILENAME,
            emitter=emitter,
            external_workspace=external_workspace,
        )
    )


def deactivate_run(token: Token) -> None:
    _ACTIVE_RUN.reset(token)


# ---------------------------------------------------------------------------
# Backend cache (one HTTP client per configuration, not per call)
# ---------------------------------------------------------------------------

_BACKEND_LOCK = threading.Lock()
_BACKEND_CACHE: dict[tuple[Any, ...], DecisionBackend] = {}


def _build_backend(settings: Any) -> DecisionBackend:
    cfg = settings.decision
    provider = get_settings().provider(cfg.provider_id)
    if provider is None or not provider.enabled:
        raise RuntimeError(f"decision provider '{cfg.provider_id}' is missing or disabled")
    key = (cfg.backend, provider.base_url, provider.api_key, cfg.model, cfg.timeout_ms)
    with _BACKEND_LOCK:
        cached = _BACKEND_CACHE.get(key)
        if cached is not None:
            return cached
        from src.decision.backends.openai_decisions import OpenAIDecisionsBackend

        backend = OpenAIDecisionsBackend(
            api_key=provider.api_key,
            base_url=provider.base_url,
            model=cfg.model,
            timeout_s=cfg.timeout_ms / 1000.0,
        )
        _BACKEND_CACHE.clear()
        _BACKEND_CACHE[key] = backend
        return backend


def reset_backend_cache() -> None:
    with _BACKEND_LOCK:
        _BACKEND_CACHE.clear()


# ---------------------------------------------------------------------------
# decide / finalize
# ---------------------------------------------------------------------------

def _append(path: Path, row: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except OSError as exc:
        print(f"  [Decision] could not write {path.name}: {exc}")


def _extract(
    answers: Answers, primary: str, labels: tuple[str, ...], metric: str
) -> tuple[Optional[str], Optional[float], Optional[float], dict[str, float]]:
    answer = answers.get(primary)
    if not answer:
        return None, None, None, {}
    label = answer.get("choice")
    probs = dict(answer.get("probs") or {})
    confidence = answer.get("confidence")
    if label not in labels:
        return None, None, confidence, probs
    gate = probs.get(label) if metric == "probability" else confidence
    return label, gate, confidence, probs


def decide(node: str, state: dict[str, Any]) -> DecisionResult:
    spec = NODES[node]
    decision_id = uuid.uuid4().hex[:16]
    settings = get_settings()
    node_cfg = settings.decision.nodes.get(node)
    mode = node_cfg.mode if node_cfg is not None else "shadow"
    run = _ACTIVE_RUN.get()

    if not settings.decision.enabled or run is None:
        return DecisionResult(decision_id=decision_id, node=node, mode="off")

    result = DecisionResult(decision_id=decision_id, node=node, mode=mode, _run=run)
    if mode == "off":
        result.mode = "off"
        return result

    if run.external_workspace and not settings.decision.allow_external_workspaces:
        result.error = "external_workspace_not_allowed"
        _log_model_row(result, state)
        return result

    threshold = (
        node_cfg.threshold
        if node_cfg is not None and node_cfg.threshold is not None
        else spec.default_threshold
    )
    metric = node_cfg.gate_metric if node_cfg is not None else "probability"

    started = time.perf_counter()
    answers: Answers = {}
    try:
        backend = _build_backend(settings)
        answers = backend.predict(render_state(state), spec.questions)
    except Exception as exc:  # noqa: BLE001 - decisions must never break a run
        result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
    result.latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    label, gate, confidence, probs = _extract(answers, spec.primary, spec.labels, metric)
    result.label = label
    result.gate = gate
    result.confidence = confidence
    result.probs = probs
    result.choices = {
        name: str(answer["choice"])
        for name, answer in answers.items()
        if answer and answer.get("choice") is not None
    }

    allowed = (
        mode == "active"
        and label is not None
        and label in spec.act_alone
        and gate is not None
        and gate >= threshold
        and (spec.guard is None or spec.guard(label, state))
    )
    result.acted = bool(allowed)

    _log_model_row(result, state, threshold=threshold, metric=metric)
    return result


def _log_model_row(
    result: DecisionResult,
    state: dict[str, Any],
    *,
    threshold: Optional[float] = None,
    metric: Optional[str] = None,
) -> None:
    run = result._run
    if run is None:
        return
    row = {
        "phase": "model",
        "decision_id": result.decision_id,
        "node": result.node,
        "mode": result.mode,
        "model_id": get_settings().decision.model,
        "model_label": result.label,
        "gate": result.gate,
        "gate_metric": metric,
        "threshold": threshold,
        "confidence": result.confidence,
        "probs": result.probs,
        "choices": result.choices,
        "acted": result.acted,
        "error": result.error,
        "latency_ms": result.latency_ms,
        "state": state,
    }
    _append(run.log_path, row)
    try:
        run.emitter.emit(
            "decision.made",
            decision_id=result.decision_id,
            node=result.node,
            mode=result.mode,
            label=result.label,
            gate=result.gate,
            acted=result.acted,
            error=result.error,
            latency_ms=result.latency_ms,
        )
    except Exception:  # noqa: BLE001 - telemetry must not affect the run
        pass


def finalize(
    result: DecisionResult,
    *,
    legacy_label: Optional[str],
) -> None:
    """Record what the existing path decided and what was finally used.

    Pass ``legacy_label=None`` when the existing path was skipped (the model
    acted), so the outcome row shows the skip rather than a fake label.
    """
    run = result._run
    if run is None or not result.enabled:
        return
    final = result.label if result.acted else legacy_label
    _append(
        run.log_path,
        {
            "phase": "outcome",
            "decision_id": result.decision_id,
            "node": result.node,
            "legacy_label": legacy_label,
            "model_label": result.label,
            "final_label": final,
            "acted": result.acted,
            "legacy_skipped": legacy_label is None,
            "agreed": legacy_label is not None and result.label == legacy_label,
        },
    )
