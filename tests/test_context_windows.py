"""Context policy across settings, provider metadata and actual chat requests."""

import pytest
from pydantic import ValidationError

from src.llm_client import resolve_model_config
from src.prompt_budget import resolve_context_window
from src.settings import MissionsSettings, reset_settings, update_settings


@pytest.mark.parametrize("configured,server,expected,source", [
    ("auto", None, 32768, "fallback"),
    ("auto", 128000, 128000, "server"),
    (131072, 8192, 8192, "server"),
    (65536, None, 65536, "provider"),
    (32768, 128000, 32768, "provider"),
])
def test_window_policy(configured, server, expected, source):
    window = resolve_context_window(configured, "provider", server)
    assert (window.context_length, window.context_source) == (expected, source)


@pytest.mark.parametrize("invalid", [0, -1, 1.1, True, "", "8192", "inherit"])
def test_invalid_window_rejected(invalid):
    with pytest.raises(ValidationError):
        MissionsSettings.model_validate({"llm": {"context_length": invalid}})
    with pytest.raises(ValidationError):
        MissionsSettings.model_validate({"llm": {"providers": [
            {"id": "p", "base_url": "http://localhost", "context_length": invalid}
        ]}})


def test_persist_inheritance_and_explicit_auto():
    update_settings({"llm": {"context_length": 128000, "providers": [
        {"id": "p", "base_url": "http://localhost"},
        {"id": "q", "base_url": "http://localhost", "context_length": "auto"},
    ]}})
    reset_settings()
    assert resolve_model_config("p", "worker").context_length == 128000
    assert resolve_model_config("q", "worker").context_length == "auto"
    update_settings({"llm": {"context_length": "auto"}})
    assert resolve_model_config("p", "worker").context_length == "auto"


@pytest.fixture
def local_client(monkeypatch):
    from unittest.mock import MagicMock

    update_settings({"llm": {"context_length": "auto", "output_mode": "auto", "providers": [
        {"id": "p", "base_url": "http://localhost/v1", "adapter": "llamacpp_qwen"}
    ]}})
    client = MagicMock()
    client.with_options.return_value = client
    client.get.return_value = {"default_generation_settings": {"n_ctx": 8192}}
    client.post.return_value = {"input_tokens": 100}
    client.chat.completions.create.return_value = []
    monkeypatch.setattr("src.llm_client._build_client", lambda cfg: client)
    return client


@pytest.mark.parametrize("prompt,thinking,expected", [
    (100, True, 2048), (7300, True, 636), (7600, False, 336), (7600, True, None),
])
def test_auto_preserves_prefix_until_minimum(local_client, prompt, thinking, expected):
    from src.llm_client import call_llm

    local_client.post.return_value = {"input_tokens": prompt}
    history = [{"role": "user", "content": "brief"}] + [
        {"role": role, "content": str(i)} for i in range(5) for role in ("assistant", "user")
    ]
    original = list(history)
    create = local_client.chat.completions.create
    kwargs = dict(messages=history, model="p", enable_thinking=thinking,
                  fit_tool_history=True, max_tokens=8192)
    if expected is None:
        with pytest.raises(RuntimeError, match="context window exceeded"):
            call_llm(**kwargs)
        create.assert_not_called()
    else:
        budget = call_llm(**kwargs).prompt_budget
        assert budget.output_tokens == create.call_args.kwargs["max_tokens"] == expected
        assert budget.server_limit == 8192 and budget.output_mode == "auto"
        assert create.call_args.kwargs["messages"] == original
        assert local_client.post.call_count == 1
    assert history == original


@pytest.mark.parametrize("mode,role_cap,requested,expected", [
    ("manual", 8192, 4096, 4096), ("manual", 500, 8192, 500),
    ("auto", 700, 8192, 700), ("auto", 8192, 1, 1),
])
def test_output_ceiling(local_client, mode, role_cap, requested, expected):
    from src.llm_client import call_llm

    update_settings({"llm": {"output_mode": mode}, "roles": {"worker": {"max_tokens": role_cap}}})
    budget = call_llm("hello", model="p", max_tokens=requested).prompt_budget
    assert budget.output_tokens == local_client.chat.completions.create.call_args.kwargs["max_tokens"] == expected


def test_task_ceilings_follow_settings_and_role_limits(local_client):
    from types import SimpleNamespace
    from src.evals.llm_judge import eval_plan_quality
    from src.llm_client import call_llm
    from src.settings import get_settings

    runtime = get_settings().runtime.model_copy()
    update_settings({"llm": {"default_max_tokens": 777, "judge_max_tokens": 600}})
    assert call_llm("hello", model="p").prompt_budget.output_tokens == 777
    ctx = SimpleNamespace(plan={"milestones": ["one"]}, user_request="hello")
    eval_plan_quality(ctx, model="p")
    assert local_client.chat.completions.create.call_args.kwargs["max_tokens"] == 600
    update_settings({"roles": {"validator": {"max_tokens": 450}}})
    eval_plan_quality(ctx, model="p")
    assert local_client.chat.completions.create.call_args.kwargs["max_tokens"] == 450
    assert get_settings().runtime == runtime
