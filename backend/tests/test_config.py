import pytest

from app.core import config


def test_settings_prefers_google_api_key_over_gemini_api_key(monkeypatch):
    config.get_settings.cache_clear()
    monkeypatch.setattr(config, "_load_env_files", lambda: None)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-key")

    settings = config.get_settings()
    assert settings.google_api_key == "google-key"
    assert settings.require_api_key() == "google-key"
    config.get_settings.cache_clear()


def test_settings_falls_back_to_gemini_api_key(monkeypatch):
    config.get_settings.cache_clear()
    monkeypatch.setattr(config, "_load_env_files", lambda: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-fallback-key")

    settings = config.get_settings()
    assert settings.google_api_key == "gemini-fallback-key"
    config.get_settings.cache_clear()


def test_require_api_key_raises_when_missing(monkeypatch):
    config.get_settings.cache_clear()
    monkeypatch.setattr(config, "_load_env_files", lambda: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    settings = config.get_settings()
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        settings.require_api_key()
    config.get_settings.cache_clear()
