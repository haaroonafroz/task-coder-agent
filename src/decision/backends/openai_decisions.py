"""OpenAI Decisions API backend (``POST /v1/decisions``, public beta).

Uses the generic ``client.post`` so it works with the installed OpenAI SDK
without an upgrade. Wire format follows the documented request and response
shapes; anything else (refusals, predicate/score answers) maps to ``None``.
"""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from src.decision.backends.base import Answers, ChoiceAnswer


def to_api_question(name: str, question: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "choice",
        "name": name,
        "instructions": question["instructions"],
        "choices": [
            {"value": value, "description": description}
            for value, description in question["criteria"].items()
        ],
    }


def parse_answers(raw: Any) -> Answers:
    answers: Answers = {}
    if not isinstance(raw, dict):
        return answers
    for item in raw.get("answers") or []:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        name = item["name"]
        if item.get("type") != "choice" or not isinstance(item.get("choice"), str):
            answers[name] = None  # refusal, or an answer type we did not ask for
            continue
        probs = {
            str(p["value"]): float(p["probability"])
            for p in item.get("probabilities") or []
            if isinstance(p, dict) and "value" in p and "probability" in p
        }
        confidence = item.get("confidence")
        answer: ChoiceAnswer = {
            "choice": item["choice"],
            "probs": probs,
            "confidence": float(confidence) if isinstance(confidence, (int, float)) else None,
        }
        answers[name] = answer
    return answers


class OpenAIDecisionsBackend:
    def __init__(self, *, api_key: str, base_url: str, model: str, timeout_s: float) -> None:
        # max_retries=0: a failed decision falls back to the existing path at once.
        self._client = OpenAI(
            api_key=api_key or "EMPTY",
            base_url=base_url,
            timeout=timeout_s,
            max_retries=0,
        )
        self._model = model

    def predict(self, input_text: str, questions: dict[str, dict[str, Any]]) -> Answers:
        body = {
            "model": self._model,
            "input": input_text,
            "questions": [to_api_question(name, q) for name, q in questions.items()],
        }
        raw = self._client.post("/decisions", body=body, cast_to=object)
        return parse_answers(raw)
