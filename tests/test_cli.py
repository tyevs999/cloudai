"""Tests for cloudai CLI commands using Click's CliRunner and a mock provider."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from cloudai.cli import main
from cloudai.config import save_config, DEFAULTS
from cloudai.providers.base import Provider
from cloudai.session import create_session, load_session


# ---------------------------------------------------------------------------
# Shared mock provider
# ---------------------------------------------------------------------------


class _MockProvider(Provider):
    RESPONSE = "Four."

    @property
    def name(self) -> str:
        return "mock"

    def chat(self, messages, stream=True) -> str | Iterator[str]:
        if stream:
            return self._stream()
        return self.RESPONSE

    def _stream(self) -> Iterator[str]:
        for w in self.RESPONSE.split():
            yield w + " "


def _make_mock_provider(provider_name, model, system_prompt=""):
    return _MockProvider(model=model, system_prompt=system_prompt)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def runner():
    return CliRunner()


@pytest.fixture()
def tmp_config(tmp_path, monkeypatch):
    """Point config and sessions at tmp_path."""
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir()
    data_dir.mkdir()

    # Patch load_config and save_config to use tmp dirs
    monkeypatch.setattr("cloudai.cli.load_config", lambda: {**DEFAULTS})
    monkeypatch.setattr(
        "cloudai.cli.set_config_value",
        lambda key, value, base=None: None,
    )
    return tmp_path


# ---------------------------------------------------------------------------
# `cloudai --help`
# ---------------------------------------------------------------------------


def test_main_help(runner):
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "cloudai" in result.output
    assert "ask" in result.output
    assert "chat" in result.output


# ---------------------------------------------------------------------------
# `cloudai ask`
# ---------------------------------------------------------------------------


def test_ask_with_prompt(runner, tmp_config):
    with patch("cloudai.cli._make_provider", side_effect=_make_mock_provider):
        result = runner.invoke(main, ["ask", "What is 2+2?"])
    assert result.exit_code == 0
    assert "Four" in result.output


def test_ask_reads_stdin(runner, tmp_config):
    with patch("cloudai.cli._make_provider", side_effect=_make_mock_provider):
        result = runner.invoke(main, ["ask"], input="What is 2+2?")
    assert result.exit_code == 0
    assert "Four" in result.output


def test_ask_no_stream(runner, tmp_config):
    with patch("cloudai.cli._make_provider", side_effect=_make_mock_provider):
        result = runner.invoke(main, ["ask", "--no-stream", "What is 2+2?"])
    assert result.exit_code == 0
    assert "Four" in result.output


def test_ask_empty_prompt_exits(runner, tmp_config):
    with patch("cloudai.cli._make_provider", side_effect=_make_mock_provider):
        # Provide empty stdin
        result = runner.invoke(main, ["ask"], input="")
    assert result.exit_code != 0


def test_ask_provider_flag(runner, tmp_config):
    received = {}

    def capture(provider_name, model, system_prompt=""):
        received["provider"] = provider_name
        return _make_mock_provider(provider_name, model, system_prompt)

    with patch("cloudai.cli._make_provider", side_effect=capture):
        runner.invoke(main, ["ask", "--provider", "gemini", "hi"])
    assert received["provider"] == "gemini"


def test_ask_model_flag(runner, tmp_config):
    received = {}

    def capture(provider_name, model, system_prompt=""):
        received["model"] = model
        return _make_mock_provider(provider_name, model, system_prompt)

    with patch("cloudai.cli._make_provider", side_effect=capture):
        runner.invoke(main, ["ask", "--model", "llama3-70b-8192", "hi"])
    assert received["model"] == "llama3-70b-8192"


# ---------------------------------------------------------------------------
# `cloudai config`
# ---------------------------------------------------------------------------


def test_config_show(runner):
    result = runner.invoke(main, ["config", "show"])
    assert result.exit_code == 0
    assert "provider" in result.output


def test_config_set(runner, tmp_path):
    with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp_path)}):
        result = runner.invoke(main, ["config", "set", "provider", "gemini"])
    assert result.exit_code == 0


def test_config_set_invalid_key(runner):
    result = runner.invoke(main, ["config", "set", "badkey", "value"])
    assert result.exit_code != 0


# ---------------------------------------------------------------------------
# `cloudai sessions`
# ---------------------------------------------------------------------------


def test_sessions_list_empty(runner, tmp_path):
    with patch.dict(os.environ, {"XDG_DATA_HOME": str(tmp_path)}):
        result = runner.invoke(main, ["sessions", "list"])
    assert result.exit_code == 0
    assert "No saved sessions" in result.output


def test_sessions_list_with_sessions(runner, tmp_path):
    sessions_dir = tmp_path / "cloudai" / "sessions"
    sessions_dir.mkdir(parents=True)
    with patch.dict(os.environ, {"XDG_DATA_HOME": str(tmp_path)}):
        create_session("alpha", provider="groq", model="x", base=sessions_dir)
        create_session("beta", provider="groq", model="x", base=sessions_dir)
        with patch("cloudai.cli.list_sessions", return_value=["alpha", "beta"]):
            result = runner.invoke(main, ["sessions", "list"])
    assert "alpha" in result.output
    assert "beta" in result.output


def test_sessions_delete_yes_flag(runner, tmp_path):
    sessions_dir = tmp_path / "cloudai" / "sessions"
    sessions_dir.mkdir(parents=True)
    create_session("todelete", provider="groq", model="x", base=sessions_dir)
    with patch("cloudai.cli.delete_session") as mock_del:
        result = runner.invoke(main, ["sessions", "delete", "--yes", "todelete"])
    assert result.exit_code == 0
    mock_del.assert_called_once_with("todelete")


def test_sessions_delete_missing(runner, tmp_path):
    with patch("cloudai.cli.delete_session", side_effect=FileNotFoundError("Session 'ghost' not found.")):
        result = runner.invoke(main, ["sessions", "delete", "--yes", "ghost"])
    assert result.exit_code != 0
