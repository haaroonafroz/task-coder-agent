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


def test_settings_api_and_generation_agree_across_windows(local_client, monkeypatch, tmp_path):
    import json
    from fastapi.testclient import TestClient
    from src.agents.llm_stream_events import LLMStreamContext
    from src.api.app import create_app
    from src.events import EventEmitter
    from src.llm_client import call_llm
    from src.settings import get_settings
    from src.settings.store import settings_path

    local_client.__enter__.return_value = local_client
    monkeypatch.setattr("src.api.routers.models._build_client", lambda cfg: local_client)
    events = tmp_path / "events.jsonl"
    emitter = EventEmitter(events, "windows")
    with TestClient(create_app()) as api:
        router = api.app.state.router
        path = "/api/v1/models/p/context?role=worker"
        for window in (8192, 16384, 32768, 65536, 131072, 128000):
            response = api.patch("/api/v1/settings", json={
                "settings": {"llm": {"context_length": window}},
            })
            assert response.status_code == 200 and api.app.state.router is router
            local_client.get.return_value = {"default_generation_settings": {"n_ctx": 131072}}
            preview = api.get(path).json()
            assert preview["context_length"] == window
            assert preview["server_limit"] == 131072
            for role, cfg in get_settings().roles:
                result = call_llm("hello", role=role, max_tokens=cfg.max_tokens,
                                  stream_context=LLMStreamContext(emitter, role))
                budget = result.prompt_budget
                assert budget.context_length == window
                assert budget.output_tokens == min(cfg.max_tokens, window // 4)
                assert budget.output_tokens == local_client.chat.completions.create.call_args.kwargs["max_tokens"]
                assert budget.prompt_tokens <= budget.prompt_limit
        local_client.get.assert_called_once()
        calls = [e["data"] for e in map(json.loads, events.read_text().splitlines()) if e["type"] == "llm.call"]
        assert len(calls) == 48
        assert calls[0]["prompt_budget"]["context_length"] == 8192
        assert calls[-1]["prompt_budget"]["context_length"] == 128000

        # A server restart can shrink the slot. Refresh updates the runtime cache too.
        local_client.get.return_value = {"default_generation_settings": {"n_ctx": 8192}}
        assert api.get(path + "&refresh=true").json()["context_length"] == 8192
        assert call_llm("small").prompt_budget.context_length == 8192
        local_client.get.return_value = {}
        assert api.patch("/api/v1/settings", json={"settings": {"llm": {"context_length": "auto"}}}).is_success
        assert api.get(path + "&refresh=true").json()["context_source"] == "fallback"
        assert call_llm("unknown").prompt_budget.context_length == 32768
        assert api.get("/api/v1/models/auto/context").status_code == 404

        before = settings_path().read_bytes()
        for invalid in ({"llm": {"context_length": -1}}, {"llm": {"output_mode": "bad"}},
                        {"roles": {"ask": {"max_tokens": 0}}}):
            assert api.patch("/api/v1/settings", json={"settings": invalid}).status_code == 400
            assert settings_path().read_bytes() == before
            assert get_settings().llm.context_length == "auto"


def test_auto_recomputes_fallback_window_and_token_field(local_client):
    from src.llm_client import call_llm

    update_settings({"llm": {"providers": [
        {"id": "large", "base_url": "http://large", "context_length": 131072},
        {"id": "small", "base_url": "http://small", "model": "small",
         "compat": "openai_reasoning", "context_length": "auto"},
    ], "fallback_order": ["large", "small"]}})
    local_client.get.return_value = {"data": [{"id": "small", "max_model_len": 8192}]}
    create = local_client.chat.completions.create
    create.side_effect = [ConnectionRefusedError(), []]
    result = call_llm("hello", role="orchestrator", max_tokens=24576)
    large, small = [c.kwargs for c in create.call_args_list]
    assert large["max_tokens"] == 24576
    assert "max_tokens" not in small and small["max_completion_tokens"] == 2048
    assert result.fallback_used and result.prompt_budget.context_length == 8192
    assert result.prompt_budget.output_tokens == 2048
    assert large["messages"] == small["messages"]


@pytest.mark.parametrize("legacy,expected", [("128000", 128000), ("auto", "auto"), ("-1", 32768)])
def test_legacy_env_migrates_to_valid_settings(tmp_path, legacy, expected):
    from src.settings import migrate_from_env_file

    env = tmp_path / ".env"
    env.write_text(f"TARGET_MODEL=tiny\nCONTEXT_LEN={legacy}\nMAX_TOKENS_WORKER=0\n")
    settings, _ = migrate_from_env_file(env)
    restored = MissionsSettings.model_validate(settings.persistable_dict())
    assert restored.llm.context_length == restored.provider("local").context_length == expected
    assert restored.roles.worker.max_tokens == MissionsSettings().roles.worker.max_tokens
