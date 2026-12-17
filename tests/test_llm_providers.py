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
        result = call_llm("hi", model="gpt-6-luna", role="orchestrator", max_tokens=32)
    assert result.prompt_budget.output_tokens == 32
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


@pytest.mark.parametrize("window", [8192, 32768, 131072])
def test_provider_window_reserves_output_and_margin(stream_client, window):
    from src.settings import get_settings

    settings = get_settings()
    settings.provider("local").context_length = window
    settings.llm.context_length = 16384
    stream_client.return_value = []
    result = call_llm("hello", model="local", max_tokens=1024)
    budget = result.prompt_budget
    assert budget.context_length == window
    assert budget.output_tokens == 1024
    assert budget.safety_margin > 0
    assert budget.prompt_limit == window - 1024 - budget.safety_margin
    assert budget.estimated and budget.count_source == "utf8_estimate"
    assert stream_client.call_args.kwargs["max_tokens"] == 1024


def test_fallback_uses_global_default_independently_of_local(stream_client):
    from src.settings import get_settings

    settings = get_settings()
    settings.provider("local").context_length = 131072
    settings.llm.context_length = 8192
    stream_client.side_effect = [ConnectionRefusedError(), []]
    result = call_llm("hello", max_tokens=512)
    assert result.fallback_used
    assert result.prompt_budget.context_length == 8192
    assert result.prompt_budget.context_source == "global"
    assert result.prompt_budget.output_tokens == 512


def test_smaller_fallback_rejects_oversize_prompt_before_generation(stream_client):
    from src.settings import get_settings

    settings = get_settings()
    settings.provider("local").context_length = 131072
    settings.provider("gemini").context_length = 8192
    stream_client.side_effect = [ConnectionRefusedError(), []]
    with pytest.raises(RuntimeError, match="gemini/gemini-flash") as exc:
        call_llm("private " * 5000, max_tokens=1024)
    message = str(exc.value)
    assert "8192" in message and "1024" in message and "margin" in message
    assert "private" not in message
    assert stream_client.call_count == 1


def test_impossible_output_skips_stream_and_can_fall_back(stream_client, tmp_path):
    from src.settings import get_settings

    settings = get_settings()
    settings.provider("local").context_length = 8192
    settings.provider("gemini").context_length = 32768
    stream_client.return_value = []
    emitter = EventEmitter(tmp_path / "events.jsonl", "s1")
    ctx = LLMStreamContext(emitter, "worker")
    with pytest.raises(RuntimeError, match="local/qwen-local.*max_tokens"):
        call_llm("brief", model="local", max_tokens=8192, stream_context=ctx)
    stream_client.assert_not_called()
    result = call_llm("brief", max_tokens=8192, stream_context=ctx)
    assert result.fallback_used
    assert stream_client.call_count == 1
    events = emitter.history()
    assert [e["data"]["model_used"] for e in events if e["type"] == "llm.stream.start"] == [
        "gemini/gemini-flash"
    ]
    [metrics] = [e["data"] for e in events if e["type"] == "llm.call"]
    assert metrics["prompt_budget"]["estimated"] is True
    assert metrics["prompt_budget"]["context_length"] == 32768
    assert "brief" not in json.dumps(metrics["prompt_budget"])


def test_llamacpp_counts_final_chat_template_and_honors_slot_limit(tmp_path, monkeypatch):
    import httpx
    from openai import OpenAI

    _add_providers(monkeypatch, tmp_path)
    requests = []
    tokens = 7000

    def serve(request):
        requests.append(request)
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 8192}})
        if request.url.path == "/v1/chat/completions/input_tokens":
            return httpx.Response(200, json={"input_tokens": tokens})
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="data: [DONE]\n\n")

    messages = [{"role": "user", "content": "Tool: read_file"}, {"role": "assistant", "content": "{}"},
                {"role": "user", "content": "source"}]
    with OpenAI(api_key="test", base_url="http://localhost/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(serve))) as client:
        with patch("src.llm_client._build_client", return_value=client):
            result = call_llm(messages=messages, system_prompt="rules", model="local", max_tokens=512)
            budget = result.prompt_budget
            assert budget.context_length == 8192 and budget.context_source == "server"
            assert budget.prompt_tokens == tokens and not budget.estimated
            counted, sent = (json.loads(request.content) for request in requests[-2:])
            assert counted["messages"] == sent["messages"] == [{"role": "system", "content": "rules"}, *messages]
            assert counted["chat_template_kwargs"] == sent["chat_template_kwargs"]
            assert counted["model"] == sent["model"] == "qwen-local"
            tokens = budget.prompt_limit
            call_llm("fits", model="local", max_tokens=512)
            tokens += 1
            with pytest.raises(RuntimeError, match="8192"):
                call_llm("overflow", model="local", max_tokens=512)
    assert sum(r.url.path == "/props" for r in requests) == 1
    assert sum(r.url.path == "/v1/chat/completions" for r in requests) == 2


def test_model_metadata_applies_only_to_selected_role_and_cannot_raise_configured_limit(tmp_path, monkeypatch):
    from src.settings import get_settings

    _add_providers(monkeypatch, tmp_path)
    provider = get_settings().provider("local")
    provider.adapter = "generic"
    provider.models_by_role = {"worker": "small"}
    provider.context_length = 32768
    client = MagicMock()
    monkeypatch.setattr("src.llm_client._build_client", lambda cfg: client)
    client.with_options.return_value.get.return_value = {"data": [
        {"id": "other", "max_model_len": 1024},
        {"id": "small", "max_model_len": 8192},
        {"id": "qwen-local", "context_length": 131072},
    ]}
    client.chat.completions.create.return_value = []
    assert call_llm("test", model="local", role="worker").prompt_budget.context_length == 8192
    assert call_llm("test", model="local", role="ask").prompt_budget.context_length == 32768


def test_legacy_server_estimates_with_cached_tokenizer_and_preserves_usage(tmp_path, monkeypatch):
    import httpx
    from openai import APIStatusError

    _add_providers(monkeypatch, tmp_path)
    client = MagicMock()
    probe = client.with_options.return_value
    probe.get.side_effect = TimeoutError()
    request = httpx.Request("POST", "http://localhost/v1/chat/completions/input_tokens")
    probe.post.side_effect = APIStatusError(
        "unsupported", response=httpx.Response(404, request=request), body=None
    )
    client.chat.completions.create.return_value = [_chunk(usage=_usage(120, 8, cached=40))]
    monkeypatch.setattr("src.llm_client._build_client", lambda cfg: client)
    tokenizer = MagicMock()
    tokenizer.encode.return_value.ids = list(range(80))
    with patch("src.prompt_budget._cached_tokenizer", return_value=tokenizer) as lookup:
        for _ in range(2):
            result = call_llm("Tool: read_file", system_prompt="rules", model="local")
    probe.post.assert_called_once()
    lookup.assert_called_with("qwen-local")
    serialized = json.loads(tokenizer.encode.call_args.args[0])
    assert [m["content"] for m in serialized["messages"]] == ["rules", "Tool: read_file"]
    assert result.prompt_budget.estimated
    assert result.prompt_budget.count_source == "tokenizer_estimate"
    assert result.prompt_budget.prompt_tokens > 80  # Includes template overhead.
    assert result.tokens_prompt == 120 and result.tokens_prefill == 80
    assert not result.tokens_estimated


def test_utf8_estimate_includes_tool_descriptions_and_message_framing():
    from src.prompt_budget import _estimate

    kwargs = {"messages": [{"role": "user", "content": "query"}]}
    with patch("src.prompt_budget._cached_tokenizer", return_value=None):
        small, source = _estimate("model", kwargs)
        kwargs["messages"].insert(0, {"role": "system", "content": "rules"})
        system, _ = _estimate("model", kwargs)
        kwargs["tools"] = [{"type": "function", "function": {"name": "read_file", "description": "文" * 100}}]
        tools, _ = _estimate("model", kwargs)
    assert source == "utf8_estimate"
    assert system > small > 0
    assert tools >= system + 100


def test_failed_small_provider_does_not_trim_larger_fallback(stream_client):
    from src.settings import get_settings

    settings = get_settings()
    settings.provider("local").context_length = 8192
    settings.provider("gemini").context_length = 32768
    messages = [{"role": "user", "content": "brief"}]
    for i in range(8):
        messages.extend([
            {"role": "assistant", "content": f"tool {i}"},
            {"role": "user", "content": str(i) * 2600},
        ])
    original = messages.copy()
    stream_client.side_effect = [ConnectionRefusedError(), []]
    result = call_llm(messages=messages, max_tokens=1024, fit_tool_history=True, system_prompt="rules")
    small, large = (call.kwargs["messages"] for call in stream_client.call_args_list)
    assert result.fallback_used
    assert small[:2] == large[:2] == [{"role": "system", "content": "rules"}, original[0]]
    assert len(small) < len(large) and small[-2:] == original[-2:]
    assert messages == large[1:] == original


def test_minimum_exchange_cannot_be_silently_discarded(stream_client):
    from src.settings import get_settings

    get_settings().provider("local").context_length = 8192
    messages = [
        {"role": "user", "content": "brief"},
        {"role": "assistant", "content": "old"},
        {"role": "user", "content": "result"},
        {"role": "assistant", "content": "latest"},
        {"role": "user", "content": "x" * 30000},
    ]
    original = messages.copy()
    with pytest.raises(RuntimeError, match="context window exceeded"):
        call_llm(messages=messages, model="local", fit_tool_history=True)
    stream_client.assert_not_called()
    assert messages == original


@pytest.mark.parametrize("role", ["worker", "hotfix"])
def test_worker_preserves_long_retry_history_despite_legacy_message_limit(stream_client, monkeypatch, role):
    from src.agents import worker
    from src.settings import get_settings

    monkeypatch.setattr(get_settings().runtime, "max_worker_history_turns", 2)
    history = [{"role": "user", "content": "pinned brief"}]
    for i in range(25):
        history.extend([{"role": "assistant", "content": str(i)}, {"role": "user", "content": "result"}])
    stream_client.return_value = [_chunk({"content": '{"status":"blocked","reason":"stop"}'})]
    worker.run_worker(
        milestone={"id": "T1", "target_files": []}, plan={}, curated_tools_md="",
        error_feedback="retry detail", retry_count=1, model="local", memory=None,
        prior_conversation=history, agent_role=role, max_tool_calls=1, max_tokens=1024,
    )
    sent = stream_client.call_args.kwargs["messages"]
    assert sent[1:-1] == history
    assert "retry detail" in sent[-1]["content"]
    assert stream_client.call_count == 1
