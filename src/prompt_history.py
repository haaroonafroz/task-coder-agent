"""Append-only tool conversations with provider-budgeted eviction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from src.prompt_budget import PromptBudget

# Conversation identity, canonical workspace, relative path and whole-file digest.
ReadSource = tuple[object, str, str, str]
Coverage = dict[ReadSource, set[int]]


class ReadBrief(dict):
    """Keep accepted prefetches and retry ownership on the pinned message."""

    def __init__(self, owner: tuple[str, str, str]):
        super().__init__(role="user", content="")
        self.owner = owner
        self.scope = object()
        self.prefetched: Coverage = {}


@dataclass(frozen=True)
class Delivery:
    source: ReadSource
    shown: frozenset[int]
    referenced: frozenset[int] = frozenset()
    # Ordinary rendering if a cut removes any referenced lines.
    fallback: str = ""
    fallback_lines: frozenset[int] = frozenset()


class ToolFeedback(dict):
    """A chat message with local delivery records indexed by rendered block."""

    def __init__(self) -> None:
        super().__init__(role="user", content="")
        self.blocks: list[str] = []
        self.reads: dict[int, Delivery] = {}
        self.prefix = self.suffix = ""

    def finish(self, *, prefix: str = "", suffix: str = "") -> None:
        self.prefix, self.suffix = prefix, suffix
        self["content"] = prefix + "\n\n".join(self.blocks) + suffix

    def restore(self, visible: Coverage) -> ToolFeedback:
        """Replay in block order, without changing history for a failed attempt."""
        result = self
        for index, read in self.reads.items():
            lines = visible.setdefault(read.source, set())
            if not read.referenced.issubset(lines):
                if result is self:
                    result = ToolFeedback()
                    result.blocks = self.blocks.copy()
                    result.reads = self.reads.copy()
                result.blocks[index] = read.fallback
                read = Delivery(read.source, read.fallback_lines)
                result.reads[index] = read
            lines.update(read.shown)
        if result is not self:
            result.finish(prefix=self.prefix, suffix=self.suffix)
        return result


def fit_history(
    messages: list[dict],
    budget: PromptBudget,
    measure: Callable[[list[dict]], PromptBudget],
) -> tuple[list[dict], PromptBudget]:
    """Choose one persistent cut only on overflow. Count restored blocks too.

    Keep the brief, newest exchange and any trailing instructions (e.g. Ask's
    final answer request). Cut only after complete request/result pairs.
    Try at most four cuts, freeing roughly a quarter of the history at a time.
    """
    if budget.prompt_tokens <= budget.prompt_limit:
        return messages, budget
    # Keep standalone validator instructions with the following exchange.
    # Trailing follow-ups stay with the latest exchange.
    cuts = [
        i + 2 for i in range(1, len(messages) - 1)
        if messages[i]["role"] == "assistant" and messages[i + 1]["role"] == "user"
    ][:-1]
    if not cuts:
        return messages, budget

    # Drop at least two exchanges when possible to avoid sliding every turn.
    # Aim for 10% spare input capacity even if the oldest exchanges were tiny.
    exchanges = len(cuts) + 1
    step = max(2, (exchanges + 3) // 4)
    best = None
    for drop in range(step, len(cuts) + step, step):
        start = cuts[min(drop, len(cuts)) - 1]
        visible: Coverage = {}
        if isinstance(messages[0], ReadBrief):
            visible = {key: lines.copy() for key, lines in messages[0].prefetched.items()}
        retained = [messages[0]]
        for message in messages[start:]:
            if isinstance(message, ToolFeedback):
                message = message.restore(visible)
            retained.append(message)
        candidate = measure(retained)
        if candidate.prompt_tokens <= candidate.prompt_limit * 0.9:
            return retained, candidate
        if best is None and candidate.prompt_tokens <= candidate.prompt_limit:
            best = retained, candidate
    # When pinned content consumes the reserve, keep the longest fitting
    # candidate. A minimum prompt that still overflows goes to the CM05 check.
    return best or (retained, candidate)
