"""Append-only tool conversations with provider-budgeted eviction."""

from __future__ import annotations

from collections.abc import Callable

from src.prompt_budget import PromptBudget

ReadId = tuple[tuple[str, int, int], str]  # resolved range and content digest


class ToolFeedback(dict):
    """A normal chat message plus local, already-rendered blocks for eviction.

    Only role and content are serialized. A repeat keeps a reference to the
    original bounded, redacted block, never the raw tool output.
    """

    def __init__(self) -> None:
        super().__init__(role="user", content="")
        self.blocks: list[str] = []
        self.sources: dict[ReadId, int] = {}
        self.repeats: dict[int, tuple[ReadId, str]] = {}
        self.prefix = self.suffix = ""

    def finish(self, *, prefix: str = "", suffix: str = "") -> None:
        self.prefix, self.suffix = prefix, suffix
        self["content"] = prefix + "\n\n".join(self.blocks) + suffix

    def restore(self, visible: set[ReadId]) -> ToolFeedback:
        """Promote the first surviving repeat, leaving prior attempts untouched."""
        visible.update(self.sources)
        result = self
        for index, (read, block) in self.repeats.items():
            if read in visible:
                continue
            if result is self:
                result = ToolFeedback()
                result.blocks = self.blocks.copy()
                result.sources = self.sources.copy()
                result.repeats = self.repeats.copy()
            result.blocks[index] = block
            result.sources[read] = index
            del result.repeats[index]
            visible.add(read)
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
        visible: set[ReadId] = set()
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
