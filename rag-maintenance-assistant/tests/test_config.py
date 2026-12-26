"""Tests for project-relative .env loading and API key validation."""

from __future__ import annotations

from pathlib import Path

import pytest

import config
from llm_client import GroqLLMClient, MissingAPIKeyError


def test_load_settings_valid_key_from_explicit_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_API_KEY=dummy-valid-token-alpha\n"
        "GROQ_MODEL=openai/gpt-oss-20b\n"
        "GROQ_MAX_TOKENS=768\n",
        encoding="utf-8",
    )

    settings = config.load_settings(env_file=env_file)
    assert settings.groq_api_key == "dummy-valid-token-alpha"
    assert settings.groq_model == "openai/gpt-oss-20b"
    assert settings.groq_max_tokens == 768
    assert config.is_placeholder_api_key(settings.groq_api_key) is False
    # load_settings must not leak values into global os.environ.
    assert "GROQ_API_KEY" not in config.os.environ


def test_load_settings_missing_and_placeholder_api_keys(tmp_path: Path) -> None:
    missing_env = tmp_path / "missing.env"
    missing_settings = config.load_settings(env_file=missing_env)
    assert missing_settings.groq_api_key is None
    assert config.is_placeholder_api_key(missing_settings.groq_api_key) is True
    with pytest.raises(MissingAPIKeyError):
        GroqLLMClient(api_key=missing_settings.groq_api_key)

    placeholder_env = tmp_path / "placeholder.env"
    placeholder_env.write_text("GROQ_API_KEY=your_groq_api_key_here\n", encoding="utf-8")
    placeholder_settings = config.load_settings(env_file=placeholder_env)
    assert config.is_placeholder_api_key(placeholder_settings.groq_api_key) is True
    with pytest.raises(MissingAPIKeyError):
        GroqLLMClient(api_key=placeholder_settings.groq_api_key)


def test_load_settings_from_different_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_project = tmp_path / "project"
    fake_project.mkdir()
    (fake_project / ".env").write_text(
        "GROQ_API_KEY=dummy-project-dir-token\nGROQ_MODEL=openai/gpt-oss-20b\n",
        encoding="utf-8",
    )
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()

    monkeypatch.setattr(config, "BASE_DIR", fake_project)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.chdir(other_cwd)

    settings = config.load_settings()
    assert settings.groq_api_key == "dummy-project-dir-token"
    assert settings.groq_model == "openai/gpt-oss-20b"


def test_env_file_valid_key_overrides_stale_empty_or_placeholder_shell_var(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_project = tmp_path / "project"
    fake_project.mkdir()
    (fake_project / ".env").write_text(
        "GROQ_API_KEY=dummy-dotenv-token\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "BASE_DIR", fake_project)

    for stale in ("", "   ", "your_groq_api_key_here"):
        monkeypatch.setenv("GROQ_API_KEY", stale)
        settings = config.load_settings()
        assert settings.groq_api_key == "dummy-dotenv-token"


def test_valid_key_in_shell_env_overrides_dotenv(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_project = tmp_path / "project"
    fake_project.mkdir()
    (fake_project / ".env").write_text(
        "GROQ_API_KEY=dummy-file-token\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "BASE_DIR", fake_project)
    monkeypatch.setenv("GROQ_API_KEY", "dummy-shell-override-token")

    settings = config.load_settings()
    assert settings.groq_api_key == "dummy-shell-override-token"


def test_settings_repr_never_exposes_api_key(tmp_path: Path) -> None:
    secret = "dummy-repr-check-token"
    env_file = tmp_path / ".env"
    env_file.write_text(f"GROQ_API_KEY={secret}\n", encoding="utf-8")
    settings = config.load_settings(env_file=env_file)
    assert secret not in repr(settings)
