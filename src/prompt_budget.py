"""Preflight the prompt for a single provider attempt, independently of usage billing."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from openai import APIError, APIStatusError, OpenAI

from src.settings.schema import DEFAULT_CONTEXT_LENGTH, ContextLength, OutputMode

SAFETY_MARGIN = 256

if TYPE_CHECKING:
    from src.llm_client import ResolvedModelConfig


@dataclass(frozen=True)
class ContextWindow:
    configured: ContextLength
    server_limit: int | None
    context_length: int
    context_source: str
    safety_margin: int = SAFETY_MARGIN


def resolve_context_window(
    configured: ContextLength, source: str, server_limit: int | None,
) -> ContextWindow:
    """Resolve the selected policy against this model's running capacity."""
    if configured == "auto":
        length = server_limit or DEFAULT_CONTEXT_LENGTH
        source = "server" if server_limit else "fallback"
    elif _positive(configured) is None:
        raise ValueError("context_length must be a positive integer or auto")
    elif server_limit is not None and server_limit < configured:
        length, source = server_limit, "server"
    else:
        length = configured
    return ContextWindow(configured, server_limit, length, source)


@dataclass(frozen=True)
class PromptBudget:
    context_length: int
    context_source: str
    prompt_tokens: int
    count_source: str
    estimated: bool
    output_tokens: int
    safety_margin: int = SAFETY_MARGIN
    server_limit: int | None = None
    output_mode: OutputMode = "manual"

    @property
    def prompt_limit(self) -> int:
        return self.context_length - self.output_tokens - self.safety_margin

    def check(self, model_used: str) -> None:
        if self.prompt_tokens > self.prompt_limit:
            raise ValueError(
                f"{model_used} context window exceeded: prompt={self.prompt_tokens} "
                f"({self.count_source}), max_tokens={self.output_tokens}, "
                f"margin={self.safety_margin}, context_length={self.context_length} "
                f"({self.context_source}). Shorten the prompt, reduce max_tokens, "
                "or choose a provider with a larger context window."
            )


@dataclass
class _ServerInfo:
    expires: float
    limit: int | None
    count_unsupported: bool = False


# Cache metadata briefly, including absent limits. Never cache prompts or clients.
_servers: dict[tuple[str, str, str, str], _ServerInfo] = {}
_lock = threading.Lock()


def reset_server_limits() -> None:
    with _lock:
        _servers.clear()


def _positive(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _discover_limit(client: OpenAI, cfg: ResolvedModelConfig) -> int | None:
    if cfg.adapter == "llamacpp_qwen":
        # /props reports the running slot size, which can be below training capacity.
        root = cfg.base_url.rstrip("/").removesuffix("/v1")
        props = client.get(f"{root}/props", cast_to=object, options={"params": {"model": cfg.model_name}})
        settings = props.get("default_generation_settings") if isinstance(props, dict) else None
        return _positive(settings.get("n_ctx")) if isinstance(settings, dict) else None

    payload = client.get("/models", cast_to=object)
    models = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(models, list):
        for model in models:
            if isinstance(model, dict) and model.get("id") == cfg.model_name:
                return _positive(model.get("max_model_len")) or _positive(model.get("context_length"))
    return None


def _server_info(client: OpenAI, cfg: ResolvedModelConfig, *, refresh: bool = False) -> _ServerInfo:
    key = (cfg.backend, cfg.base_url, cfg.adapter, cfg.model_name)
    now = time.monotonic()
    with _lock:
        cached = _servers.get(key)
        if not refresh and cached and now < cached.expires:
            return cached
    try:
        limit = _discover_limit(client, cfg)
    except (APIError, OSError, ValueError):
        limit = None
    info = _ServerInfo(now + 60, limit)
    with _lock:
        for stale in [k for k, v in _servers.items() if v.expires <= now]:
            del _servers[stale]
        _servers[key] = info
    return info


def inspect_context_window(client: OpenAI, cfg: ResolvedModelConfig, *, refresh: bool = False) -> ContextWindow:
    probe = client.with_options(timeout=2.0, max_retries=0)
    server = _server_info(probe, cfg, refresh=refresh)
    return resolve_context_window(cfg.context_length, cfg.context_source, server.limit)


@lru_cache(maxsize=4)
def _cached_tokenizer(model: str):
    """Use only the selected model's local tokenizer. Never download weights or run model code."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from tokenizers import Tokenizer

        path = try_to_load_from_cache(model, "tokenizer.json")
        if isinstance(path, str):
            tokenizer = Tokenizer.from_file(path)
            tokenizer.no_truncation()
            tokenizer.no_padding()
            return tokenizer
    except Exception:
        # Local caches can contain incompatible tokenizer formats.
        pass
    return None


def _estimate(model: str, kwargs: dict[str, Any]) -> tuple[int, str]:
    # The harness embeds tool descriptions in system/user messages. Include
    # native schemas too if present, with headroom for role and generation markers.
    prompt = {k: kwargs[k] for k in ("messages", "tools", "response_format") if k in kwargs}
    serialized = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
    overhead = 8 * (len(kwargs["messages"]) + 1)
    tokenizer = _cached_tokenizer(model)
    if tokenizer is not None:
        count = len(tokenizer.encode(serialized, add_special_tokens=False).ids)
        return count + overhead, "tokenizer_estimate"
    # Allow three UTF-8 bytes per token, rounded up, instead of four characters.
    return (len(serialized.encode("utf-8")) + 2) // 3 + overhead, "utf8_estimate"


def resolve_prompt_budget(
    client: OpenAI, cfg: ResolvedModelConfig, kwargs: dict[str, Any]
) -> PromptBudget:
    """Budget the final chat request, including the actual generation field."""
    output = _positive(kwargs.get("max_completion_tokens", kwargs.get("max_tokens")))
    if output is None:
        raise ValueError(f"{cfg.backend}/{cfg.model_name} requires a positive max_tokens")
    probe = client.with_options(timeout=2.0, max_retries=0)
    server = _server_info(probe, cfg)
    resolved = resolve_context_window(cfg.context_length, cfg.context_source, server.limit)
    window, source = resolved.context_length, resolved.context_source

    count = None
    if cfg.adapter == "llamacpp_qwen" and not server.count_unsupported:
        # Match the SDK's extra_body merge so the server applies the same template.
        body = kwargs.copy()
        body.update(body.pop("extra_body", {}))
        try:
            data = probe.post("/chat/completions/input_tokens", cast_to=object, body=body)
            if isinstance(data, dict):
                count = _positive(data.get("input_tokens"))
        except APIStatusError as exc:
            if exc.status_code in (404, 405, 501):
                server.count_unsupported = True
        except (APIError, OSError, ValueError):
            pass
    estimated = count is None
    method = "llamacpp.input_tokens"
    if count is None:
        count, method = _estimate(cfg.model_name, kwargs)

    output = min(output, cfg.role_max_tokens)
    if cfg.output_mode == "auto":
        # Reasoning and visible text share one completion allowance. Prefer
        # reducing this reservation to evicting cached exchanges. Keep the
        # floor on overflow so history fitting (or check) can handle it.
        minimum = min(output, 512 if cfg.thinking_level != "off" else 256)
        available = window - count - SAFETY_MARGIN
        output = max(minimum, min(output, window // 4, available))
    return PromptBudget(
        window, source, count, method, estimated, output,
        server_limit=server.limit, output_mode=cfg.output_mode,
    )
