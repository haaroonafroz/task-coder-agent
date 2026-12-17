"""Settings store, .env migration, and env overlay."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.settings import get_settings, migrate_from_env_file, reset_settings, update_settings
from src.settings.store import SettingsFileError, load_settings, settings_path, secrets_path


def test_defaults_boot_without_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    reset_settings()
    settings = get_settings()
    assert settings.qdrant.mode == "embedded"
    assert settings.llm.providers == []
    assert settings.roles.worker.temperature == 0.5
    assert settings.roles.worker.max_tokens == 12288
    assert settings.roles.ask.max_tokens == 4096
    assert settings.roles.compact.thinking_enabled is False


@pytest.mark.parametrize("payload", ["", " \n", "{}"])
def test_empty_settings_load_defaults(tmp_path: Path, monkeypatch, payload: str) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path))
    settings_path().write_text(payload, encoding="utf-8")
    assert load_settings().runtime.context.text_tool_results is True
    assert settings_path().read_text(encoding="utf-8") == payload


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ('{\n  // invalid JSON comment\n  "llm": {"providers": []}\n}', r"Invalid JSON.*line 2, column 3"),
        ("null", r"Invalid settings.*document"),
        ('{"llm": {"providers": [{"id": "local"}]}}', r"Invalid settings.*llm\.providers\.0\.base_url"),
    ],
)
def test_invalid_settings_are_not_treated_as_empty(
    tmp_path: Path, monkeypatch, payload: str, message: str
) -> None:
    path = settings_path(tmp_path)
    path.write_text(payload, encoding="utf-8")
    with monkeypatch.context() as env:
        env.setenv("TASK_CODER_HOME", str(tmp_path))
        with pytest.raises(SettingsFileError, match=message) as error:
            load_settings()
    assert str(path) in str(error.value)
    assert path.read_text(encoding="utf-8") == payload


def test_migrate_from_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "\n".join([
            "LLM_SPECULATIVE_URL=http://127.0.0.1:8001/v1",
            "TARGET_MODEL=qwen-test",
            "OPENAI_API_KEY=sk-test",
            "OPENAI_LLM_MODEL=gpt-4o",
            "LLM_TEMPERATURE_WORKER=0.2",
            "QDRANT_URL=https://qdrant.example:6333",
            "QDRANT_API_KEY=qkey",
        ]),
        encoding="utf-8",
    )
    settings, secrets = migrate_from_env_file(env)
    assert settings.provider("local") is not None
    assert settings.provider("local").model == "qwen-test"
    assert settings.provider("gpt4o") is not None
    assert secrets["provider.gpt4o"] == "sk-test"
    assert settings.qdrant.mode == "http"
    assert settings.qdrant.url.startswith("https://qdrant")
    assert secrets["qdrant"] == "qkey"
    assert settings.roles.worker.temperature == 0.2


def test_update_settings_persists_and_redacts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    reset_settings()
    update_settings({
        "llm": {
            "providers": [{
                "id": "local",
                "label": "llama.cpp",
                "base_url": "http://127.0.0.1:8001/v1",
                "adapter": "llamacpp_qwen",
                "model": "qwen",
                "enabled": True,
                "api_key": "secret-key",
            }],
            "fallback_order": ["local"],
        }
    })
    settings = get_settings()
    assert settings.provider("local").api_key == "secret-key"
    reloaded = load_settings()
    assert reloaded.fallback_ids() == ["local"]
    assert reloaded.provider("local").model == "qwen"
    assert reloaded.provider("local").api_key == "secret-key"
    dumped = settings.persistable_dict()
    assert "api_key" not in dumped["llm"]["providers"][0]
    redacted = settings.redacted_dict()
    assert redacted["llm"]["providers"][0]["api_key"] == ""
    assert redacted["llm"]["providers"][0]["api_key_set"] is True
    assert "secret-key" not in settings_path().read_text(encoding="utf-8")
    assert "secret-key" in secrets_path().read_text(encoding="utf-8")


def test_empty_api_key_preserves_existing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    reset_settings()
    update_settings({
        "llm": {
            "providers": [{
                "id": "openai",
                "base_url": "https://api.openai.com/v1",
                "adapter": "openai",
                "model": "gpt-4o",
                "api_key": "keep-me",
            }]
        }
    })
    from src.api.routers.settings import _preserve_secrets
    current = get_settings()
    patch = {
        "llm": {
            "providers": [{
                "id": "openai",
                "base_url": "https://api.openai.com/v1",
                "adapter": "openai",
                "model": "gpt-4o-mini",
                "api_key": "",
            }]
        }
    }
    preserved = _preserve_secrets(current, patch)
    assert preserved["llm"]["providers"][0]["api_key"] == "keep-me"


def test_context_settings_defaults_and_legacy_load(tmp_path: Path, monkeypatch) -> None:
    from src.settings.schema import MissionsSettings

    monkeypatch.setenv("TASK_CODER_HOME", str(tmp_path / "home"))
    reset_settings()
    settings = get_settings()
    assert settings.runtime.context.text_tool_results is True
    assert settings.runtime.context.context_refs_prefetch is False

    legacy = MissionsSettings.model_validate({"runtime": {"max_worker_tool_calls": 7}})
    assert legacy.runtime.context.read_file_dedupe is True
    assert legacy.runtime.max_worker_tool_calls == 7
