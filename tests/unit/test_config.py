import pytest

from core.config import Settings, load_settings


def test_load_settings_reads_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEON_APP_NAME", "LEON-Test")
    monkeypatch.setenv("LEON_ENV", "testing")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "90")
    monkeypatch.setenv("LEON_MAX_MESSAGES", "12")
    monkeypatch.setenv("LEON_MAX_SESSIONS", "50")

    settings = load_settings(load_env_file=False)

    assert settings.app_name == "LEON-Test"
    assert settings.env == "testing"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.ollama_model == "qwen3:8b"
    assert settings.ollama_timeout == 90.0
    assert settings.max_conversation_messages == 12
    assert settings.max_sessions == 50


def test_load_settings_rejects_invalid_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OLLAMA_TIMEOUT", "not-a-number")

    with pytest.raises(ValueError, match="OLLAMA_TIMEOUT"):
        load_settings(load_env_file=False)


def test_settings_rejects_non_positive_timeout() -> None:
    with pytest.raises(ValueError, match="OLLAMA_TIMEOUT"):
        Settings(ollama_timeout=0)
