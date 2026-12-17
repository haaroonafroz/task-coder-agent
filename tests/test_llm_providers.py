"""Generic OpenAI-compatible provider resolution and adapters."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from openai.types.chat import ChatCompletionChunk

from src.agents.llm_stream_events import LLMStreamContext
from src.events import EventEmitter
from src.llm_client import (
    apply_unsupported_param,
    call_llm,
    get_model_catalog,
    RequestProfile,
    reset_learned_profiles,
    resolve_model_config,
    resolve_request_profile,
    _candidate_ids,
)
from src.settings import reset_settings, update_settings


def _add_providers(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    reset_settings()
    update_settings({
        "llm": {
            "providers": [
                {
                    "id": "local",
                    "base_url": "http://127.0.0.1:8001/v1",
                    "adapter": "llamacpp_qwen",
                    "model": "qwen-local",
                    "enabled": True,
                },
                {
                    "id": "gemini",
                    "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                    "adapter": "gemini_openai",
                    "model": "gemini-flash",
                    "enabled": True,
                    "api_key": "g-key",
                },
            ],
            "fallback_order": ["local", "gemini"],
        }
    })


def test_catalog_includes_auto_and_providers(tmp_path, monkeypatch) -> None:
    _add_providers(monkeypatch, tmp_path)
    catalog = get_model_catalog()
    keys = [e["key"] for e in catalog]
    assert keys[0] == "auto"
    assert "local" in keys
    assert "gemini" in keys


def test_no_providers_raises_clear_error(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reset_settings()
    with pytest.raises(RuntimeError, match="No LLM providers configured"):
        call_llm("hello", model="auto")


def test_llamacpp_adapter_sends_chat_template_kwargs(tmp_path, monkeypatch) -> None:
    _add_providers(monkeypatch, tmp_path)
    cfg = resolve_model_config("local", "orchestrator")
    assert cfg.adapter == "llamacpp_qwen"
    assert cfg.model_name == "qwen-local"

    captured = {}

    class _Stream:
        def __iter__(self):
            return iter(())

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _Stream()

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create
    with patch("src.llm_client._build_client", return_value=client):
        call_llm("hi", model="local", role="orchestrator", max_tokens=16)
    assert "chat_template_kwargs" in captured.get("extra_body", {})
    assert captured["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


def test_gemini_adapter_strips_seed(tmp_path, monkeypatch) -> None:
    _add_providers(monkeypatch, tmp_path)
    captured = {}

    class _Stream:
        def __iter__(self):
            return iter(())

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _Stream()

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create
    with patch("src.llm_client._build_client", return_value=client):
        call_llm("hi", model="gemini", role="worker", max_tokens=16)
    assert "seed" not in captured
    assert "stream_options" not in captured


def _add_openai_models(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    reset_learned_profiles()
    reset_settings()
    update_settings({
        "llm": {
            "providers": [
                {
                    "id": "gpt4o",
                    "base_url": "https://api.openai.com/v1",
                    "adapter": "openai",
                    "model": "gpt-4o",
                    "enabled": True,
                    "api_key": "sk-test",
                    "compat": "auto",
                },
                {
                    "id": "gpt-6-luna",
                    "base_url": "https://api.openai.com/v1",
                    "adapter": "openai",
                    "model": "gpt-6-luna",
                    "enabled": True,
                    "api_key": "sk-test",
                    "compat": "auto",
                },
            ],
            "fallback_order": ["gpt4o", "gpt-6-luna"],
        }
    })


class _Stream:
    def __iter__(self):
        return iter(())


def _status_error(param: str):
    import httpx
    from openai import APIStatusError

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    body = {
        "error": {
            "message": (
                f"Unsupported parameter: '{param}' is not supported with this model. "
                f"Use 'max_completion_tokens' instead."
            ),
            "type": "invalid_request_error",
            "param": param,
            "code": "unsupported_parameter",
        }
    }
    response = httpx.Response(400, request=request, json=body)
    return APIStatusError(body["error"]["message"], response=response, body=body)


def test_gpt4o_uses_classic_max_tokens(tmp_path, monkeypatch) -> None:
    _add_openai_models(monkeypatch, tmp_path)
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _Stream()

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create
    with patch("src.llm_client._build_client", return_value=client):
        call_llm("hi", model="gpt4o", role="worker", max_tokens=32)
    assert captured.get("max_tokens") == 32
    assert "max_completion_tokens" not in captured
    assert "temperature" in captured
    assert "reasoning_effort" not in captured


def test_gpt6_luna_uses_completion_tokens_without_sampling(tmp_path, monkeypatch) -> None:
    _add_openai_models(monkeypatch, tmp_path)
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return _Stream()

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create
    with patch("src.llm_client._build_client", return_value=client):
        call_llm("hi", model="gpt-6-luna", role="orchestrator", max_tokens=32)
    assert captured.get("max_completion_tokens") == 32
    assert "max_tokens" not in captured
    assert "temperature" not in captured
    assert "top_p" not in captured
    assert "seed" not in captured
    assert captured.get("reasoning_effort") in {"high", "medium", "low"}


def test_unsupported_max_tokens_retries_same_provider(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    reset_learned_profiles()
    reset_settings()
    update_settings({
        "llm": {
            "providers": [{
                "id": "custom",
                "base_url": "https://api.openai.com/v1",
                "adapter": "openai",
                "model": "mystery-model",
                "enabled": True,
                "api_key": "sk-test",
                "compat": "classic",
            }],
            "fallback_order": ["custom"],
        }
    })
    calls: list[dict] = []

    def fake_create(**kwargs):
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise _status_error("max_tokens")
        return _Stream()

    client = MagicMock()
    client.chat.completions.create.side_effect = fake_create
    with patch("src.llm_client._build_client", return_value=client):
        call_llm("hi", model="custom", role="worker", max_tokens=8)
    assert len(calls) == 2
    assert "max_tokens" in calls[0]
    assert calls[1]["max_completion_tokens"] == 8
    assert "max_tokens" not in calls[1]


def test_request_profile_heuristic_and_override() -> None:
    reset_learned_profiles()
    auto_luna = resolve_request_profile(
        adapter="openai", model_name="gpt-6-luna", compat="auto"
    )
    assert auto_luna.token_field == "max_completion_tokens"
    assert auto_luna.sampling is False
    classic = resolve_request_profile(
        adapter="openai", model_name="gpt-6-luna", compat="classic"
    )
    assert classic.token_field == "max_tokens"
    local = resolve_request_profile(
        adapter="llamacpp_qwen", model_name="gpt-6-luna", compat="auto"
    )
    assert local.token_field == "max_tokens"


def test_apply_unsupported_param_renames_token_field() -> None:
    profile = RequestProfile()
    assert apply_unsupported_param(profile, "max_tokens") is True
    assert profile.token_field == "max_completion_tokens"
    assert apply_unsupported_param(profile, "max_tokens") is False


def test_disabled_provider_falls_back_to_enabled_chain(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    reset_learned_profiles()
    reset_settings()
    update_settings({
        "llm": {
            "providers": [
                {
                    "id": "local",
                    "base_url": "http://127.0.0.1:8001/v1",
                    "adapter": "llamacpp_qwen",
                    "model": "qwen",
                    "enabled": False,
                },
                {
                    "id": "gpt4o",
                    "base_url": "https://api.openai.com/v1",
                    "adapter": "openai",
                    "model": "gpt-4o",
                    "enabled": True,
                    "api_key": "sk-test",
                },
            ],
            "fallback_order": ["local", "gpt4o"],
        }
    })
    assert _candidate_ids("local") == ["gpt4o"]
    assert _candidate_ids("auto") == ["gpt4o"]


def _chunk(delta=None, **extra):
    """Use the SDK's usage objects and its dictionary-shaped llama.cpp extras."""
    choices = [] if delta is None else [{"index": 0, "delta": delta}]
    return ChatCompletionChunk(
        id="test", created=0, model="test", object="chat.completion.chunk",
        choices=choices, **extra,
    )


def _usage(prompt, generated, cached=None):
    usage = dict(prompt_tokens=prompt, completion_tokens=generated, total_tokens=prompt + generated)
    if cached is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return usage


@pytest.fixture
def stream_client(tmp_path, monkeypatch):
    _add_providers(monkeypatch, tmp_path)
    with patch("src.llm_client._build_client") as build:
        yield build.return_value.chat.completions.create


def test_llamacpp_final_timings_and_first_reasoning_delta(stream_client, tmp_path):
    emitter = EventEmitter(tmp_path / "events.jsonl", "s1")
    ctx = LLMStreamContext(emitter, "worker")
    with patch("src.llm_client.time") as clock:
        clock.perf_counter.return_value = 10.0

        def chunks():
            yield _chunk({"role": "assistant"})
            clock.perf_counter.return_value = 10.125
            yield _chunk({"reasoning_content": "think"})
            clock.perf_counter.return_value = 10.5
            yield _chunk({"content": "ok"})
            yield _chunk(
                usage=_usage(120, 4, cached=100),
                timings={"cache_n": 100, "prompt_n": 20, "prompt_ms": 8.25},
            )

        stream_client.return_value = chunks()
        result = call_llm("hello", model="local", stream_context=ctx)

    assert result.ttft_ms == result.prefill_ms == 125
    assert result.decode_ms == 375
    assert result.server_prompt_ms == 8.25
    assert (result.tokens_cached, result.tokens_prefill) == (100, 20)
    events = [json.loads(line) for line in emitter.events_path.read_text().splitlines()]
    [metrics] = [e["data"] for e in events if e["type"] == "llm.call"]
    [end] = [e["data"] for e in events if e["type"] == "llm.stream.end"]
    assert metrics == end
    assert metrics["tokens_cached_source"] == "timings.cache_n"
    assert metrics["tokens_prefill_source"] == "timings.prompt_n"
    assert metrics["tokens_prompt_source"] == "usage.prompt_tokens"
    assert metrics["tokens_cached"] == 100 and metrics["tokens_prefill"] == 20
    assert metrics["server_prompt_ms"] == 8.25 and metrics["ttft_ms"] == 125


@pytest.mark.parametrize("cached, fresh", [(0, 100), (75, 25), (100, 0), (None, None)])
def test_usage_on_choice_preserves_zero_and_missing_cache(stream_client, cached, fresh):
    stream_client.return_value = [_chunk({"content": "ok"}, usage=_usage(100, 2, cached))]
    result = call_llm("hello", model="local")
    assert result.tokens_cached == cached
    assert result.tokens_prefill == fresh
    assert result.server_prompt_ms is None
    assert result.ttft_ms is not None
    if cached is None:
        assert result.tokens_cached_source is result.tokens_prefill_source is None
    else:
        assert result.tokens_cached_source == "usage.prompt_tokens_details.cached_tokens"
        assert result.tokens_prefill_source == "prompt_minus_cached"


def test_split_timings_without_usage_preserve_measured_zero(stream_client):
    stream_client.return_value = [
        _chunk({"content": "ok"}, timings={"cache_n": 40}),
        _chunk(timings={"prompt_n": 0, "prompt_ms": 0}),
    ]
    result = call_llm("hello", model="local")
    assert result.tokens_prompt == result.tokens_cached == 40
    assert result.tokens_prompt_source == "cache_plus_prefill"
    assert result.tokens_prefill == result.server_prompt_ms == 0
    assert result.tokens_estimated  # Only the completion needed an estimate.
    assert result.tokens_generated_source == "estimated"


def test_reported_zero_usage_is_not_estimated(stream_client):
    stream_client.return_value = [_chunk(usage=_usage(0, 0, cached=0))]
    result = call_llm("hello", model="local")
    assert result.tokens_prompt == result.tokens_generated == 0
    assert result.tokens_cached == result.tokens_prefill == 0
    assert not result.tokens_estimated


def test_invalid_timings_do_not_overwrite_usage_or_create_negative_counts(stream_client):
    stream_client.return_value = [
        _chunk({"content": "ok"}, usage=_usage(8, 1, cached=10)),
        _chunk(timings={"cache_n": -1, "prompt_n": -1, "prompt_ms": float("nan")}),
    ]
    result = call_llm("hello", model="local")
    assert result.tokens_cached == 10
    assert result.tokens_prefill is result.tokens_prefill_source is None
    assert result.server_prompt_ms is None


def test_estimated_prompt_never_drives_cache_arithmetic(stream_client):
    stream_client.return_value = [_chunk({"content": "ok"}, timings={"cache_n": 1})]
    result = call_llm("hello world", model="local")
    assert result.tokens_estimated and result.tokens_prompt_source == "estimated"
    assert result.tokens_cached == 1
    assert result.tokens_prefill is result.tokens_prefill_source is None


def test_empty_stream_preserves_unknown_metrics_and_legacy_timer(stream_client):
    stream_client.return_value = []
    result = call_llm("hello", model="local")
    assert result.ttft_ms is result.server_prompt_ms is None
    assert result.tokens_cached is result.tokens_prefill is None
    assert result.prefill_ms == result.total_ms


def test_protocol_fallback_records_only_successful_provider(stream_client, tmp_path):
    emitter = EventEmitter(tmp_path / "events.jsonl", "s1")
    ctx = LLMStreamContext(emitter, "ask", visible=False)

    def failed_stream():
        yield _chunk({"content": "discard"}, timings={"cache_n": 15, "prompt_ms": 7})
        raise ConnectionRefusedError("disconnected")

    stream_client.side_effect = [
        failed_stream(), [_chunk({"content": "reply"}), _chunk(usage=_usage(21, 2, cached=0))],
    ]
    result = call_llm("hello", role="ask", stream_context=ctx)
    assert result.fallback_used and result.text == "reply"
    [event] = [json.loads(line) for line in emitter.events_path.read_text().splitlines()]
    assert event["type"] == "llm.call"
    metrics = event["data"]
    assert metrics["model_used"] == "gemini/gemini-flash"
    assert metrics["tokens_cached"] == 0 and metrics["tokens_prefill"] == 21
    assert metrics["server_prompt_ms"] is None
    assert "output_preview" not in metrics and "thinking_preview" not in metrics
    totals = json.loads((tmp_path / "session.json").read_text())["token_usage"]
    assert totals["calls"] == 1 and totals["prompt"] == 21
