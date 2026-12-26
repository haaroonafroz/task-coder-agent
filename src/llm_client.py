"""
OpenAI-compatible LLM client for the Missions harness.

Providers are named connections (base_url + api_key + model) loaded from
settings. Vendor quirks live in adapters:

  generic / openai     — stock Chat Completions
  gemini_openai        — Gemini's OpenAI-compat endpoint + thinking_config
  llamacpp_qwen        — llama.cpp chat_template_kwargs for Qwen thinking
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Literal
from urllib.parse import urlparse

from openai import OpenAI, APIConnectionError, APIStatusError

from src.prompt_budget import PromptBudget, reset_server_limits, resolve_prompt_budget
from src.prompt_history import fit_history
from src.settings import ADAPTER_UNSUPPORTED_PARAMS, get_settings
from src.settings.schema import ContextLength, OutputMode, RoleSettings

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
ModelChoice = str  # "auto" or a provider id
AgentRole = Literal[
    "triage", "orchestrator", "worker", "hotfix", "reviewer", "validator",
    "ask", "compact",
]
ThinkingLevel = Literal["off", "minimal", "low", "medium", "high", "xhigh"]
TokenField = Literal["max_tokens", "max_completion_tokens"]


@dataclass
class RequestProfile:
    """Wire-format knobs for one (endpoint, model) pair.

    Role settings still supply the *values* (token budget, temperature,
    thinking level). This object only says which Chat Completions fields
    the model will accept.
    """

    token_field: TokenField = "max_tokens"
    sampling: bool = True
    reasoning: bool = False
    drop: set[str] = field(default_factory=set)

    def snapshot(self) -> "RequestProfile":
        return RequestProfile(
            token_field=self.token_field,
            sampling=self.sampling,
            reasoning=self.reasoning,
            drop=set(self.drop),
        )


@dataclass(frozen=True)
class ResolvedModelConfig:
    """Concrete model + thinking settings for one (provider, role) pair."""

    backend: str
    role: AgentRole
    base_url: str
    api_key: str
    model_name: str
    thinking_level: ThinkingLevel
    context_length: ContextLength
    context_source: str
    output_mode: OutputMode
    role_max_tokens: int
    adapter: str = "generic"
    compat: str = "auto"


@dataclass
class LLMResult:
    text: str
    model_used: str
    prefill_ms: float  # Legacy client timer. Use server_prompt_ms for server processing.
    decode_ms: float
    total_ms: float
    tokens_generated: int
    tokens_prompt: int = 0
    fallback_used: bool = False
    thinking_level: Optional[str] = None
    thinking_text: str = ""
    tokens_estimated: bool = False
    ttft_ms: Optional[float] = None
    server_prompt_ms: Optional[float] = None
    tokens_cached: Optional[int] = None
    tokens_prefill: Optional[int] = None
    tokens_cached_source: Optional[str] = None
    tokens_prefill_source: Optional[str] = None
    tokens_prompt_source: Optional[str] = None
    tokens_generated_source: Optional[str] = None
    prompt_budget: Optional[PromptBudget] = None


def _field(obj: Any, key: str) -> Any:
    """SDK usage objects have attributes, while provider extras can be dicts."""
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _count(obj: Any, key: str, previous: Optional[int]) -> Optional[int]:
    value = _field(obj, key)
    return value if type(value) is int and value >= 0 else previous


@dataclass
class _StreamUsage:
    """Last reported values for a single provider attempt, including usage-only chunks."""

    prompt: Optional[int] = None
    generated: Optional[int] = None
    usage_cached: Optional[int] = None
    cache_n: Optional[int] = None
    prompt_n: Optional[int] = None
    prompt_ms: Optional[float] = None

    def observe(self, chunk: Any) -> None:
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self.prompt = _count(usage, "prompt_tokens", self.prompt)
            self.generated = _count(usage, "completion_tokens", self.generated)
            details = _field(usage, "prompt_tokens_details")
            self.usage_cached = _count(details, "cached_tokens", self.usage_cached)

        timings = getattr(chunk, "timings", None)
        if timings is not None:
            self.cache_n = _count(timings, "cache_n", self.cache_n)
            self.prompt_n = _count(timings, "prompt_n", self.prompt_n)
            ms = _field(timings, "prompt_ms")
            if type(ms) in (int, float) and ms >= 0 and math.isfinite(ms):
                self.prompt_ms = float(ms)


_PROFILE_LOCK = threading.Lock()
_LEARNED_PROFILES: dict[tuple[str, str], RequestProfile] = {}
_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6", "gpt-7")


def reset_learned_profiles() -> None:
    """Drop process-local request-profile cache (tests)."""
    with _PROFILE_LOCK:
        _LEARNED_PROFILES.clear()
    reset_server_limits()


def _profile_cache_key(base_url: str, model_name: str) -> tuple[str, str]:
    return ((base_url or "").rstrip("/").lower(), (model_name or "").strip().lower())


def _looks_openai_reasoning(model_name: str) -> bool:
    text = (model_name or "").strip().split("/")[-1].lower()
    if not text:
        return False
    for prefix in _REASONING_PREFIXES:
        if text == prefix or text.startswith(f"{prefix}-") or text.startswith(f"{prefix}."):
            return True
        if prefix.startswith("gpt-") and text.startswith(prefix):
            return True
    return False


def _classic_profile() -> RequestProfile:
    return RequestProfile(token_field="max_tokens", sampling=True, reasoning=False)


def _openai_reasoning_profile() -> RequestProfile:
    return RequestProfile(
        token_field="max_completion_tokens",
        sampling=False,
        reasoning=True,
    )


def resolve_request_profile(
    *,
    adapter: str,
    model_name: str,
    compat: str = "auto",
    base_url: str = "",
) -> RequestProfile:
    """Pick a request shape for this model.

    Precedence: learned cache → explicit ``compat`` → model-id heuristic
    (openai adapter only) → classic ``max_tokens``.
    """
    key = _profile_cache_key(base_url, model_name)
    with _PROFILE_LOCK:
        cached = _LEARNED_PROFILES.get(key)
        if cached is not None:
            return cached.snapshot()

    adapter = adapter or "generic"
    if adapter in {"llamacpp_qwen", "gemini_openai"}:
        return _classic_profile()

    mode = (compat or "auto").strip().lower()
    if mode == "classic":
        return _classic_profile()
    if mode == "openai_reasoning":
        return _openai_reasoning_profile()
    if adapter == "openai" and _looks_openai_reasoning(model_name):
        return _openai_reasoning_profile()
    return _classic_profile()


def _remember_profile(base_url: str, model_name: str, profile: RequestProfile) -> None:
    with _PROFILE_LOCK:
        _LEARNED_PROFILES[_profile_cache_key(base_url, model_name)] = profile.snapshot()


def _role_settings(role: AgentRole) -> RoleSettings:
    return get_settings().roles.for_role(role)


def _normalize_thinking(
    role_cfg: RoleSettings,
    adapter: str,
    *,
    reasoning: bool = False,
) -> ThinkingLevel:
    effort = (role_cfg.thinking or "medium").strip().lower()
    enabled = role_cfg.thinking_enabled
    if effort == "off" or not enabled:
        return "off"
    aliases = {"high": "xhigh", "max": "xhigh"}
    if not reasoning:
        aliases["minimal"] = "low"
    effort = aliases.get(effort, effort)
    if adapter == "llamacpp_qwen":
        if effort not in ("low", "medium", "xhigh"):
            effort = "medium"
        return effort  # type: ignore[return-value]
    if adapter == "gemini_openai":
        if effort not in ("off", "minimal", "low", "medium", "high"):
            effort = "medium"
        return effort  # type: ignore[return-value]
    if reasoning:
        if effort == "xhigh":
            effort = "high"
        if effort not in ("minimal", "low", "medium", "high"):
            effort = "medium"
        return effort  # type: ignore[return-value]
    return "off"


def resolve_model_config(backend: str, role: AgentRole) -> ResolvedModelConfig:
    """Resolve provider + role into a concrete chat-completions config."""
    if backend == "auto":
        raise KeyError("resolve_model_config does not accept backend='auto'")
    settings = get_settings()
    provider = settings.provider(backend)
    if provider is None or not provider.enabled:
        raise KeyError(f"Unknown or disabled provider: {backend}")
    role_cfg = _role_settings(role)
    adapter = provider.adapter or "generic"
    compat = getattr(provider, "compat", "auto") or "auto"
    model_name = provider.model_for_role(role)
    profile = resolve_request_profile(
        adapter=adapter,
        model_name=model_name,
        compat=compat,
        base_url=provider.base_url,
    )
    configured = provider.context_length
    if configured is None:
        configured = settings.llm.context_length
    return ResolvedModelConfig(
        backend=backend,
        role=role,
        base_url=provider.base_url,
        api_key=provider.api_key or "EMPTY",
        context_length=configured,
        output_mode=settings.llm.output_mode,
        role_max_tokens=role_cfg.max_tokens,
        context_source="provider" if provider.context_length is not None else "global",
        model_name=model_name,
        thinking_level=_normalize_thinking(role_cfg, adapter, reasoning=profile.reasoning),
        adapter=adapter,
        compat=compat,
    )


def get_model_catalog() -> list[dict[str, Any]]:
    """Return the configured provider catalog, with a synthetic ``auto`` entry."""
    settings = get_settings()
    roles = (
        "triage", "orchestrator", "worker", "hotfix", "reviewer", "validator",
        "ask", "compact",
    )
    entries: list[dict[str, Any]] = []
    for provider in settings.llm.providers:
        models_by_role = {role: provider.model_for_role(role) for role in roles}
        thinking_by_role: dict[str, str] = {}
        for role in roles:
            model_name = provider.model_for_role(role)
            profile = resolve_request_profile(
                adapter=provider.adapter,
                model_name=model_name,
                compat=getattr(provider, "compat", "auto") or "auto",
                base_url=provider.base_url,
            )
            thinking_by_role[role] = _normalize_thinking(
                settings.roles.for_role(role),
                provider.adapter,
                reasoning=profile.reasoning,
            )
        configured = provider.context_length if provider.context_length is not None else settings.llm.context_length
        entries.append({
            "key": provider.id,
            "label": provider.display_label(),
            "base_url": provider.base_url,
            "adapter": provider.adapter,
            "compat": getattr(provider, "compat", "auto") or "auto",
            "enabled": provider.enabled,
            "model": provider.model_for_role("orchestrator"),
            "models_by_role": models_by_role,
            "thinking_by_role": thinking_by_role,
            "context_length": None if configured == "auto" else configured,
            "api_key_set": bool(provider.api_key),
        })

    fallback = settings.fallback_ids()
    auto_label = (
        "(auto — " + " → ".join(fallback) + ")"
        if fallback
        else "(auto — no providers configured)"
    )
    entries.insert(0, {
        "key": "auto",
        "label": "Auto",
        "base_url": "",
        "adapter": "generic",
        "enabled": bool(fallback),
        "model": auto_label,
        "models_by_role": {role: "(fallback chain)" for role in roles},
        "thinking_by_role": {role: "per-provider" for role in roles},
        "context_length": None,  # Each auto attempt has its own window.
        "api_key_set": False,
    })
    return entries


def span_model_name(backend: str, role: AgentRole) -> str:
    """Best-effort label for telemetry; never raises on a disabled provider."""
    if not backend or backend == "auto":
        return "auto"
    try:
        return resolve_model_config(backend, role).model_name
    except KeyError:
        return backend


def _candidate_ids(model: ModelChoice) -> list[str]:
    settings = get_settings()
    if model and model != "auto":
        provider = settings.provider(model)
        if provider is not None and provider.enabled:
            return [model]
        reason = "unknown" if provider is None else "disabled"
        print(
            f"[LLMClient] Provider '{model}' is {reason}; "
            "using the enabled fallback chain."
        )
    ids = settings.fallback_ids()
    if not ids:
        raise RuntimeError(
            "No LLM providers configured. Open Settings and add a local "
            "OpenAI-compatible URL or a cloud API key."
        )
    return ids


def _gemini_extra_body(thinking_level: ThinkingLevel) -> dict[str, Any]:
    return {
        "extra_body": {
            "google": {
                "thinking_config": {
                    "thinking_level": thinking_level,
                    "include_thoughts": False,
                }
            }
        }
    }


def _build_client(cfg: ResolvedModelConfig) -> OpenAI:
    return OpenAI(api_key=cfg.api_key or "EMPTY", base_url=cfg.base_url)


def _openai_reasoning_effort(thinking_level: ThinkingLevel) -> Optional[str]:
    if thinking_level in {"off", ""}:
        return None
    if thinking_level == "xhigh":
        return "high"
    if thinking_level in {"minimal", "low", "medium", "high"}:
        return thinking_level
    return "medium"


def _build_chat_kwargs(
    cfg: ResolvedModelConfig,
    *,
    chat_messages: list[dict[str, Any]],
    role_cfg: RoleSettings,
    max_tokens: int,
    json_mode: bool,
    thinking_level: ThinkingLevel,
    profile: RequestProfile,
    seed: int,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = dict(
        model=cfg.model_name or "default",
        messages=chat_messages,
        stream=True,
        stream_options={"include_usage": True},
    )
    kwargs[profile.token_field] = max_tokens
    if profile.sampling:
        sampling_values = {
            "temperature": role_cfg.temperature,
            "top_p": role_cfg.top_p,
            "seed": seed,
        }
        for key, value in sampling_values.items():
            if key not in profile.drop:
                kwargs[key] = value

    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    if cfg.adapter == "llamacpp_qwen":
        template_kwargs: dict[str, Any] = {
            "enable_thinking": thinking_level != "off",
        }
        if thinking_level != "off":
            template_kwargs["reasoning_effort"] = thinking_level
        kwargs["extra_body"] = {"chat_template_kwargs": template_kwargs}

    if cfg.adapter == "gemini_openai" and thinking_level not in ("off",):
        kwargs["extra_body"] = _gemini_extra_body(thinking_level)["extra_body"]

    if profile.reasoning and cfg.adapter not in {"llamacpp_qwen", "gemini_openai"}:
        effort = _openai_reasoning_effort(thinking_level)
        if effort:
            kwargs["reasoning_effort"] = effort

    for param in ADAPTER_UNSUPPORTED_PARAMS.get(cfg.adapter, set()):
        kwargs.pop(param, None)
    for param in profile.drop:
        kwargs.pop(param, None)
    return kwargs


def _unsupported_param(exc: APIStatusError) -> Optional[str]:
    body = exc.body if isinstance(getattr(exc, "body", None), dict) else {}
    err = body.get("error") if isinstance(body, dict) else {}
    if not isinstance(err, dict):
        err = {}
    param = err.get("param")
    if isinstance(param, str) and param.strip():
        return param.strip()
    message = str(err.get("message") or exc)
    match = re.search(
        r"unsupported parameter:\s*'([a-z0-9_]+)'",
        message,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1)
    return None


def _is_param_compat_error(exc: APIStatusError) -> bool:
    if getattr(exc, "status_code", None) != 400:
        return False
    body = exc.body if isinstance(getattr(exc, "body", None), dict) else {}
    err = body.get("error") if isinstance(body, dict) else {}
    code = err.get("code") if isinstance(err, dict) else ""
    message = str(err.get("message") if isinstance(err, dict) else exc).lower()
    return code == "unsupported_parameter" or "unsupported parameter" in message


def apply_unsupported_param(profile: RequestProfile, param: str) -> bool:
    """Mutate ``profile`` so the next attempt omits/renames ``param``.

    Returns False when the profile already accounted for it (stop retrying).
    """
    name = (param or "").strip()
    if not name:
        return False
    if name == "max_tokens":
        if profile.token_field == "max_completion_tokens":
            return False
        profile.token_field = "max_completion_tokens"
        return True
    if name == "max_completion_tokens":
        if profile.token_field == "max_tokens":
            return False
        profile.token_field = "max_tokens"
        return True
    if name in {"temperature", "top_p", "seed"}:
        if name in profile.drop:
            return False
        profile.drop.add(name)
        if {"temperature", "top_p", "seed"} <= profile.drop:
            profile.sampling = False
        return True
    if name in profile.drop:
        return False
    profile.drop.add(name)
    if name == "reasoning_effort":
        profile.reasoning = False
    return True


def probe_provider(
    base_url: str,
    api_key: str = "",
    timeout: float = 5.0,
) -> tuple[bool, list[str], Optional[str]]:
    """Call GET {base_url}/models and return (ok, model ids, error)."""
    url = (base_url or "").rstrip("/")
    if not url:
        return False, [], "base_url is empty"
    if not url.endswith("/models"):
        url = url + "/models"
    headers = {"Accept": "application/json"}
    if api_key and api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return False, [], f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:  # noqa: BLE001
        return False, [], str(exc)

    models: list[str] = []
    data = payload.get("data", payload) if isinstance(payload, dict) else payload
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict) and item.get("id"):
                models.append(str(item["id"]))
            elif isinstance(item, str):
                models.append(item)
    return True, models, None


def tcp_reachable(url: str, timeout: float = 2.0) -> tuple[bool, Optional[str]]:
    if not url:
        return True, None
    try:
        parsed = urlparse(url)
        host = parsed.hostname or "localhost"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        import socket
        with socket.create_connection((host, port), timeout=timeout):
            return True, None
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def call_llm(
    prompt: Optional[str] = None,
    model: ModelChoice = "auto",
    max_tokens: Optional[int] = None,
    system_prompt: Optional[str] = None,
    json_mode: bool = False,
    role: AgentRole = "worker",
    enable_thinking: Optional[bool] = None,
    messages: Optional[list[dict[str, Any]]] = None,
    stream_context: Any = None,
    fit_tool_history: bool = False,
) -> LLMResult:
    """
    Send a prompt to the selected LLM and return the result with precise timing.

    ``model`` is ``auto`` or a configured provider id. ``auto`` walks
    ``settings.llm.fallback_order``. With ``fit_tool_history``, a successful
    call updates the caller's conversation in place to the history sent.
    """
    if max_tokens is None:
        max_tokens = get_settings().llm.default_max_tokens
    candidates = _candidate_ids(model)
    last_exc: Optional[Exception] = None

    for attempt, model_key in enumerate(candidates):
        try:
            return _call_single(
                prompt=prompt,
                model_key=model_key,
                role=role,
                max_tokens=max_tokens,
                system_prompt=system_prompt,
                json_mode=json_mode,
                fallback_used=(attempt > 0),
                enable_thinking_override=enable_thinking,
                messages=messages,
                stream_context=stream_context,
                fit_tool_history=fit_tool_history,
            )
        except (APIConnectionError, ConnectionRefusedError, OSError) as exc:
            print(f"[LLMClient] {model_key} unreachable: {exc}. Trying next.")
            last_exc = exc
        except APIStatusError as exc:
            if exc.status_code == 400 and _is_param_compat_error(exc):
                print(
                    f"[LLMClient] {model_key} still rejected request shape "
                    f"after retries ({exc}). Trying next."
                )
                last_exc = exc
            elif exc.status_code in (400, 429) or exc.status_code >= 500:
                print(f"[LLMClient] {model_key} HTTP {exc.status_code} — trying next.")
                last_exc = exc
            elif exc.status_code in (401, 403):
                print(f"[LLMClient] {model_key} auth error ({exc.status_code}) — trying next.")
                last_exc = exc
            else:
                raise
        except Exception as exc:
            print(f"[LLMClient] {model_key} error: {exc}. Trying next.")
            last_exc = exc

    raise RuntimeError(
        f"All LLM backends failed. Last error: {last_exc}"
    ) from last_exc


def _call_single(
    prompt: Optional[str],
    model_key: str,
    role: AgentRole,
    max_tokens: int,
    system_prompt: Optional[str],
    json_mode: bool,
    fallback_used: bool,
    enable_thinking_override: Optional[bool],
    messages: Optional[list[dict[str, Any]]] = None,
    stream_context: Any = None,
    fit_tool_history: bool = False,
) -> LLMResult:
    """Execute a single streaming call to the given provider."""
    cfg = resolve_model_config(model_key, role)
    role_cfg = _role_settings(role)
    settings = get_settings()

    thinking_level = cfg.thinking_level
    if enable_thinking_override is not None and cfg.adapter == "llamacpp_qwen":
        thinking_level = "medium" if enable_thinking_override else "off"
        cfg = replace(cfg, thinking_level=thinking_level)

    model_used = f"{model_key}/{cfg.model_name}"
    client = _build_client(cfg)

    def serialize(history: list[dict]) -> list[dict]:
        wire = [{"role": "system", "content": system_prompt}] if system_prompt else []
        wire.extend({"role": m["role"], "content": m.get("content", "")} for m in history)
        return wire

    original = messages if messages is not None else [{"role": "user", "content": prompt or ""}]
    chat_messages = serialize(original)
    profile = resolve_request_profile(
        adapter=cfg.adapter,
        model_name=cfg.model_name,
        compat=cfg.compat,
        base_url=cfg.base_url,
    )
    last_shape_exc: Optional[APIStatusError] = None
    stream = None
    t0 = time.perf_counter()
    for _attempt in range(5):
        kwargs = _build_chat_kwargs(
            cfg,
            chat_messages=chat_messages,
            role_cfg=role_cfg,
            max_tokens=max_tokens,
            json_mode=json_mode,
            thinking_level=thinking_level,
            profile=profile,
            seed=settings.llm.seed,
        )
        budget = resolve_prompt_budget(client, cfg, kwargs)
        retained = original
        if fit_tool_history and 0 < budget.prompt_limit < budget.prompt_tokens:
            def measure(candidate: list[dict]) -> PromptBudget:
                return resolve_prompt_budget(client, cfg, dict(kwargs, messages=serialize(candidate)))

            retained, budget = fit_history(original, budget, measure)
            kwargs["messages"] = serialize(retained)
        budget.check(model_used)
        kwargs[profile.token_field] = budget.output_tokens
        if stream_context is not None and _attempt == 0:
            stream_context.start(model_used=model_used, thinking_level=thinking_level)
        try:
            t0 = time.perf_counter()
            stream = client.chat.completions.create(**kwargs)
            break
        except APIStatusError as exc:
            if not _is_param_compat_error(exc):
                raise
            param = _unsupported_param(exc) or ""
            print(
                f"[LLMClient] {model_key}/{cfg.model_name} unsupported "
                f"parameter {param or '(unknown)'} — adapting request."
            )
            if not apply_unsupported_param(profile, param or "max_tokens"):
                raise
            _remember_profile(cfg.base_url, cfg.model_name, profile)
            last_shape_exc = exc
            stream = None
    if stream is None:
        if last_shape_exc is not None:
            raise last_shape_exc
        raise RuntimeError(f"{model_key} failed to start a completion stream")

    t_first: Optional[float] = None
    content_chunks: list[str] = []
    thinking_chunks: list[str] = []
    pending_thinking = ""
    pending_content = ""
    usage = _StreamUsage()
    delta_flush = 48

    def _flush(channel: str, pending: str) -> str:
        if stream_context is not None and pending:
            stream_context.delta(channel, pending)
        return ""

    for chunk in stream:
        usage.observe(chunk)
        if not getattr(chunk, "choices", None):
            continue

        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None)
        content = getattr(delta, "content", None)

        if t_first is None and (reasoning or content):
            t_first = time.perf_counter()

        if reasoning:
            thinking_chunks.append(reasoning)
            pending_thinking += reasoning
            if len(pending_thinking) >= delta_flush:
                pending_thinking = _flush("thinking", pending_thinking)

        if content:
            content_chunks.append(content)
            pending_content += content
            if len(pending_content) >= delta_flush:
                pending_content = _flush("content", pending_content)

    pending_thinking = _flush("thinking", pending_thinking)
    pending_content = _flush("content", pending_content)

    t2 = time.perf_counter()
    ttft_ms = round((t_first - t0) * 1000.0, 2) if t_first is not None else None
    decode_ms = (t2 - t_first) * 1000.0 if t_first is not None else 0.0
    total_ms = (t2 - t0) * 1000.0

    if fallback_used:
        print(
            f"[LLMClient] Using fallback: {model_key}/{cfg.model_name} "
            f"(role={role}, thinking={thinking_level})"
        )

    thinking_text = "".join(thinking_chunks)
    text = "".join(content_chunks)

    # Prefer server counters. Derive only from reported counts, before estimating
    # missing totals for legacy session accounting.
    cached = usage.cache_n
    cached_source = "timings.cache_n" if cached is not None else None
    if cached is None and usage.usage_cached is not None:
        cached = usage.usage_cached
        cached_source = "usage.prompt_tokens_details.cached_tokens"
    fresh = usage.prompt_n
    fresh_source = "timings.prompt_n" if fresh is not None else None
    prompt_tokens = usage.prompt
    prompt_source = "usage.prompt_tokens" if prompt_tokens is not None else None
    if cached is not None:
        if fresh is None and prompt_tokens is not None and prompt_tokens >= cached:
            fresh = prompt_tokens - cached
            fresh_source = "prompt_minus_cached"
        elif prompt_tokens is None and fresh is not None:
            prompt_tokens = cached + fresh
            prompt_source = "cache_plus_prefill"

    completion_tokens = usage.generated
    completion_source = "usage.completion_tokens" if completion_tokens is not None else None
    if prompt_tokens is None:
        blob = "".join(str(message.get("content") or "") for message in kwargs["messages"])
        if blob:
            prompt_tokens = max(1, len(blob) // 4)
            prompt_source = "estimated"
    if completion_tokens is None:
        generated_blob = text + thinking_text
        if generated_blob:
            completion_tokens = max(1, len(generated_blob) // 4)
            completion_source = "estimated"

    result = LLMResult(
        text=text,
        model_used=model_used,
        prefill_ms=ttft_ms if ttft_ms is not None else round(total_ms, 2),
        ttft_ms=ttft_ms,
        server_prompt_ms=usage.prompt_ms,
        decode_ms=round(decode_ms, 2),
        total_ms=round(total_ms, 2),
        tokens_generated=completion_tokens or 0,
        tokens_prompt=prompt_tokens or 0,
        prompt_budget=budget,
        tokens_cached=cached,
        tokens_prefill=fresh,
        tokens_cached_source=cached_source,
        tokens_prefill_source=fresh_source,
        tokens_prompt_source=prompt_source,
        tokens_generated_source=completion_source,
        fallback_used=fallback_used,
        thinking_level=thinking_level,
        thinking_text=thinking_text,
        tokens_estimated="estimated" in (prompt_source, completion_source),
    )

    if stream_context is not None:
        stream_context.finish(
            result,
            thinking_text=thinking_text,
            output_text=text,
        )

    # A failed stream or smaller failed provider must never evict history.
    if messages is not None and retained is not original:
        messages[:] = retained
    return result
