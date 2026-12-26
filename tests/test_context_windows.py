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
