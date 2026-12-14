"""Tests for cloudai REPL command parsing and session round-trips."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator
from unittest.mock import patch
import io

import pytest

from cloudai.providers.base import Provider
from cloudai.repl import parse_command, run_repl
from cloudai.session import create_session, load_session, save_session


# ---------------------------------------------------------------------------
# Mock provider
# ---------------------------------------------------------------------------


class _MockProvider(Provider):
    RESPONSE = "Mock response."

    @property
    def name(self) -> str:
        return "mock"

    def chat(self, messages, stream=True) -> str | Iterator[str]:
        if stream:
            yield self.RESPONSE
        else:
            return self.RESPONSE


# ---------------------------------------------------------------------------
# parse_command
# ---------------------------------------------------------------------------


def test_parse_non_command():
    cmd, rest = parse_command("hello world")
    assert cmd == ""
    assert rest == "hello world"


def test_parse_exit():
    cmd, rest = parse_command("/exit")
    assert cmd == "/exit"
    assert rest == ""


def test_parse_system_with_text():
    cmd, rest = parse_command("/system You are a pirate.")
    assert cmd == "/system"
    assert rest == "You are a pirate."


def test_parse_save():
    cmd, rest = parse_command("/save my-session")
    assert cmd == "/save"
    assert rest == "my-session"


def test_parse_load():
    cmd, rest = parse_command("/load   my-session  ")
    assert cmd == "/load"
    assert rest == "my-session"


def test_parse_case_insensitive():
    cmd, rest = parse_command("/EXIT")
    assert cmd == "/exit"


def test_parse_list():
    cmd, rest = parse_command("/list")
    assert cmd == "/list"
    assert rest == ""


# ---------------------------------------------------------------------------
# REPL run loop — /exit immediately
# ---------------------------------------------------------------------------


def _run_with_input(session, input_lines, tmp_path):
    """Helper: run REPL with scripted input lines."""
    provider = _MockProvider(model="mock-model")
    inputs = "\n".join(input_lines) + "\n"
    with patch("builtins.input", side_effect=input_lines + [EOFError]):
        run_repl(provider=provider, session=session, sessions_base=tmp_path)


def test_repl_exits_on_exit_command(tmp_path):
    session = create_session("s1", provider="mock", model="x", base=tmp_path)
    # Should complete without raising
    with patch("builtins.input", side_effect=["/exit"]):
        run_repl(
            _MockProvider(model="x"),
            session=session,
            sessions_base=tmp_path,
        )


def test_repl_exits_on_quit_command(tmp_path):
    session = create_session("s2", provider="mock", model="x", base=tmp_path)
    with patch("builtins.input", side_effect=["/quit"]):
        run_repl(
            _MockProvider(model="x"),
            session=session,
            sessions_base=tmp_path,
        )


def test_repl_exits_on_eof(tmp_path):
    session = create_session("s3", provider="mock", model="x", base=tmp_path)
    with patch("builtins.input", side_effect=[EOFError]):
        run_repl(
            _MockProvider(model="x"),
            session=session,
            sessions_base=tmp_path,
        )


# ---------------------------------------------------------------------------
# REPL — message round-trip
# ---------------------------------------------------------------------------


def test_repl_saves_conversation(tmp_path):
    """After a user message the session on disk should contain it."""
    session = create_session("conv1", provider="mock", model="x", base=tmp_path)

    with patch("builtins.input", side_effect=["Hello AI", "/exit"]):
        run_repl(
            _MockProvider(model="x"),
            session=session,
            sessions_base=tmp_path,
        )

    reloaded = load_session("conv1", base=tmp_path)
    roles = [m["role"] for m in reloaded["messages"]]
    assert "user" in roles
    assert "assistant" in roles


def test_repl_clear_command(tmp_path):
    session = create_session("clr1", provider="mock", model="x", base=tmp_path)
    # Add some messages first
    session["messages"] = [{"role": "user", "content": "hi"}]
    save_session(session, base=tmp_path)

    with patch("builtins.input", side_effect=["/clear", "/exit"]):
        run_repl(
            _MockProvider(model="x"),
            session=session,
            sessions_base=tmp_path,
        )

    reloaded = load_session("clr1", base=tmp_path)
    assert reloaded["messages"] == []


def test_repl_system_command(tmp_path):
    session = create_session("sys1", provider="mock", model="x", base=tmp_path)

    with patch("builtins.input", side_effect=["/system Be a pirate.", "/exit"]):
        run_repl(
            _MockProvider(model="x"),
            session=session,
            sessions_base=tmp_path,
        )

    reloaded = load_session("sys1", base=tmp_path)
    assert reloaded["system_prompt"] == "Be a pirate."


def test_repl_save_and_load(tmp_path):
    """Save a session under a new name, then load it back."""
    session = create_session("orig", provider="mock", model="x", base=tmp_path)

    inputs = ["Hello!", "/save copy", "/exit"]
    with patch("builtins.input", side_effect=inputs):
        run_repl(
            _MockProvider(model="x"),
            session=session,
            sessions_base=tmp_path,
        )

    # The saved copy should exist and have the conversation
    copy = load_session("copy", base=tmp_path)
    assert len(copy["messages"]) >= 2  # user + assistant


def test_repl_load_command(tmp_path):
    # Create a session with existing messages
    s = create_session("existing", provider="mock", model="x", base=tmp_path)
    s["messages"] = [{"role": "user", "content": "pre-loaded msg"}]
    save_session(s, base=tmp_path)

    fresh = create_session("fresh", provider="mock", model="x", base=tmp_path)

    inputs = [f"/load existing", "/exit"]
    with patch("builtins.input", side_effect=inputs):
        run_repl(
            _MockProvider(model="x"),
            session=fresh,
            sessions_base=tmp_path,
        )

    # The fresh session object should now contain the loaded messages
    assert any(m["content"] == "pre-loaded msg" for m in fresh["messages"])
