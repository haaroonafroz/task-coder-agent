"""Backend contract: answer a set of choice questions over one input text."""

from __future__ import annotations

from typing import Any, Optional, Protocol, TypedDict


class ChoiceAnswer(TypedDict):
    choice: str
    probs: dict[str, float]
    confidence: Optional[float]


# question name -> answer, or None when the model refused / the answer is unusable
Answers = dict[str, Optional[ChoiceAnswer]]


class DecisionBackend(Protocol):
    def predict(self, input_text: str, questions: dict[str, dict[str, Any]]) -> Answers:
        """Return one entry per question name. Raise on transport failure."""
        ...
