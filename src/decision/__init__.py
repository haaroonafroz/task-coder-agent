"""Decision-model integration for automated triage points.

Public surface used by the harness:

- ``decide(node, state)`` -> ``DecisionResult`` (never raises)
- ``finalize(result, legacy_label=...)`` -> records the existing path's outcome
- ``activate_run`` / ``deactivate_run`` -> bind a run's log file and emitter

Human-decision pauses are not decision nodes and cannot be reached from here.
"""

from src.decision.nodes import NODES, NodeSpec
from src.decision.service import (
    DecisionResult,
    activate_run,
    deactivate_run,
    decide,
    finalize,
    reset_backend_cache,
)

__all__ = [
    "NODES",
    "DecisionResult",
    "NodeSpec",
    "activate_run",
    "deactivate_run",
    "decide",
    "finalize",
    "reset_backend_cache",
]
