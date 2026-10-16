"""Decision points: the questions asked, labels allowed, and what may act alone.

Every node here is an *automated* triage choice that today is made by an LLM
call or a rule. Human-decision pauses (plan approval, review_fix, fix_followup,
fix_unverified, hotfix_followup) are intentionally absent: no model answer may
create, skip, or resolve one of them.

Questions use a neutral ``criteria`` dict; each backend translates it to its
own wire format. Every question is a single-choice question with 2-4 options.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# (label, state) -> bool. Lets a node refuse an otherwise-allowed label when
# the deterministic evidence contradicts it.
Guard = Callable[[str, dict[str, Any]], bool]


@dataclass(frozen=True)
class NodeSpec:
    name: str
    questions: dict[str, dict[str, Any]]
    primary: str
    act_alone: frozenset[str]
    default_threshold: float = 0.75
    guard: Optional[Guard] = None
    labels: tuple[str, ...] = field(init=False, default=())

    def __post_init__(self) -> None:
        if self.primary not in self.questions:
            raise ValueError(f"{self.name}: primary question missing")
        criteria = self.questions[self.primary]["criteria"]
        object.__setattr__(self, "labels", tuple(criteria.keys()))
        unknown = self.act_alone - set(self.labels)
        if unknown:
            raise ValueError(f"{self.name}: act_alone not in labels: {sorted(unknown)}")


def _choice(instructions: str, criteria: dict[str, str]) -> dict[str, Any]:
    return {"instructions": instructions, "criteria": criteria}


def _fix_verify_guard(label: str, state: dict[str, Any]) -> bool:
    # NEEDS_REWORK is only allowed alone when a deterministic check really failed.
    if label == "NEEDS_REWORK":
        return int(state.get("deterministic_failures", 0)) > 0
    return True


def _explore_guard(label: str, state: dict[str, Any]) -> bool:
    # Exploring an empty workspace is pointless; "none" is always safe.
    if label == "none":
        return True
    return bool(state.get("has_meaningful_code"))


NODES: dict[str, NodeSpec] = {
    "route": NodeSpec(
        name="route",
        primary="route",
        act_alone=frozenset({"mission", "review"}),
        questions={
            "route": _choice(
                "Which execution route fits this coding request?",
                {
                    "mission": "new feature, refactor, multi-component or ambiguous work that needs a plan",
                    "hotfix": "one localized defect with evident affected files and a small bounded change",
                    "review": "user explicitly asks to review or audit code without editing it",
                },
            ),
        },
    ),
    "explore_mode": NodeSpec(
        name="explore_mode",
        primary="explore",
        act_alone=frozenset({"none", "light", "full"}),
        guard=_explore_guard,
        questions={
            "explore": _choice(
                "How much workspace exploration does planning need?",
                {
                    "none": "context is already established by triage or an escalation brief",
                    "light": "small resume or targeted change in files that are already known",
                    "full": "unfamiliar existing codebase or a cross-cutting change",
                },
            ),
        },
    ),
    "validator_verdict": NodeSpec(
        name="validator_verdict",
        primary="verdict",
        act_alone=frozenset({"FAIL"}),
        questions={
            "verdict": _choice(
                "The validation command failed. Is this an implementation defect the worker can fix within the current scope, or a flawed plan?",
                {
                    "FAIL": "code is wrong or incomplete; the worker can fix it within the current packet",
                    "REPLAN": "the packet is impossible as specified: wrong targets, missing scope, or contradictory criteria",
                },
            ),
        },
    ),
    "fix_verify": NodeSpec(
        name="fix_verify",
        primary="verdict",
        act_alone=frozenset({"NEEDS_REWORK", "UNVERIFIED"}),
        guard=_fix_verify_guard,
        questions={
            "verdict": _choice(
                "Given the deterministic checks and the diff, what is the state of this fix?",
                {
                    "VERIFIED": "checks pass and the diff satisfies every fix criterion",
                    "NEEDS_REWORK": "a compile or lint check failed, or the diff misses a criterion",
                    "UNVERIFIED": "no tests or toolchain are available to prove the fix",
                    "ESCALATE_TO_MISSION": "the fix needs structural changes beyond this packet",
                },
            ),
        },
    ),
    "escalation": NodeSpec(
        name="escalation",
        primary="decision",
        act_alone=frozenset({"stay_hotfix"}),
        questions={
            "decision": _choice(
                "After this failed focused fix, is the remaining work still local?",
                {
                    "stay_hotfix": "remaining work is localized to the same few files",
                    "escalate_mission": "work is cross-cutting or architectural and needs a plan",
                },
            ),
            "risk": _choice(
                "How risky is changing the affected area?",
                {
                    "low": "isolated internal code",
                    "medium": "shared modules or tests",
                    "high": "public API, migrations, build or dependency configuration",
                },
            ),
            "scope_type": _choice(
                "What is the scope of the remaining work?",
                {
                    "localized": "one module",
                    "cross_cutting": "several modules",
                    "architectural": "a design or structure change",
                },
            ),
        },
    ),
    "retry_gate": NodeSpec(
        name="retry_gate",
        primary="next",
        act_alone=frozenset({"stop"}),
        default_threshold=0.95,
        questions={
            "next": _choice(
                "Will another worker attempt likely fix this validation failure?",
                {
                    "retry": "the failure changed or progressed and the feedback gives a clear next step",
                    "stop": "the same failure persists with no progress; more attempts are futile",
                },
            ),
        },
    ),
    "blocked_gate": NodeSpec(
        name="blocked_gate",
        primary="next",
        act_alone=frozenset({"replan", "blocked"}),
        questions={
            "next": _choice(
                "The worker is blocked. Is the plan at fault?",
                {
                    "replan": "targets, scope, or the contract are wrong; the orchestrator must repair the packet",
                    "blocked": "an external blocker that replanning will not fix",
                },
            ),
        },
    ),
}
