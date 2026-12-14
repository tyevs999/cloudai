"""Tests for cloudai.session."""

from __future__ import annotations

import json

import pytest

from cloudai.session import (
    append_message,
    create_session,
    delete_session,
    list_sessions,
    load_session,
    save_session,
)


# ---------------------------------------------------------------------------
# create_session
# ---------------------------------------------------------------------------


def test_create_session_returns_correct_shape(tmp_path):
    s = create_session("test1", provider="groq", model="llama3-8b-8192", base=tmp_path)
    assert s["name"] == "test1"
    assert s["provider"] == "groq"
    assert s["model"] == "llama3-8b-8192"
    assert s["system_prompt"] == ""
    assert s["messages"] == []


def test_create_session_persists_file(tmp_path):
    create_session("test2", provider="groq", model="llama3-8b-8192", base=tmp_path)
    path = tmp_path / "test2.json"
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["name"] == "test2"


def test_create_session_with_system_prompt(tmp_path):
    s = create_session(
        "test3",
        provider="gemini",
        model="gemini-1.5-flash",
        system_prompt="Be concise.",
        base=tmp_path,
    )
    assert s["system_prompt"] == "Be concise."


def test_create_session_duplicate_raises(tmp_path):
    create_session("dup", provider="groq", model="x", base=tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        create_session("dup", provider="groq", model="x", base=tmp_path)


def test_create_session_invalid_name(tmp_path):
    with pytest.raises(ValueError, match="Invalid session name"):
        create_session("bad name!", provider="groq", model="x", base=tmp_path)


# ---------------------------------------------------------------------------
# load_session
# ---------------------------------------------------------------------------


def test_load_session_round_trip(tmp_path):
    create_session("load1", provider="groq", model="llama3-8b-8192", base=tmp_path)
    s = load_session("load1", base=tmp_path)
    assert s["name"] == "load1"
    assert s["provider"] == "groq"


def test_load_session_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_session("ghost", base=tmp_path)


# ---------------------------------------------------------------------------
# save_session
# ---------------------------------------------------------------------------


def test_save_session_persists_messages(tmp_path):
    s = create_session("save1", provider="groq", model="x", base=tmp_path)
    append_message(s, "user", "Hello!")
    append_message(s, "assistant", "Hi there!")
    save_session(s, base=tmp_path)

    reloaded = load_session("save1", base=tmp_path)
    assert len(reloaded["messages"]) == 2
    assert reloaded["messages"][0] == {"role": "user", "content": "Hello!"}
    assert reloaded["messages"][1] == {"role": "assistant", "content": "Hi there!"}


def test_save_session_overwrites(tmp_path):
    s = create_session("save2", provider="groq", model="x", base=tmp_path)
    append_message(s, "user", "first")
    save_session(s, base=tmp_path)

    s["system_prompt"] = "Updated prompt"
    save_session(s, base=tmp_path)

    reloaded = load_session("save2", base=tmp_path)
    assert reloaded["system_prompt"] == "Updated prompt"


# ---------------------------------------------------------------------------
# list_sessions
# ---------------------------------------------------------------------------


def test_list_sessions_empty(tmp_path):
    assert list_sessions(base=tmp_path) == []


def test_list_sessions_multiple(tmp_path):
    create_session("alpha", provider="groq", model="x", base=tmp_path)
    create_session("beta", provider="groq", model="x", base=tmp_path)
    create_session("gamma", provider="groq", model="x", base=tmp_path)
    assert list_sessions(base=tmp_path) == ["alpha", "beta", "gamma"]


# ---------------------------------------------------------------------------
# delete_session
# ---------------------------------------------------------------------------


def test_delete_session(tmp_path):
    create_session("del1", provider="groq", model="x", base=tmp_path)
    delete_session("del1", base=tmp_path)
    assert list_sessions(base=tmp_path) == []


def test_delete_session_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        delete_session("ghost", base=tmp_path)


# ---------------------------------------------------------------------------
# append_message
# ---------------------------------------------------------------------------


def test_append_message(tmp_path):
    s = create_session("msg1", provider="groq", model="x", base=tmp_path)
    append_message(s, "user", "Hello")
    append_message(s, "assistant", "World")
    assert len(s["messages"]) == 2
    assert s["messages"][1]["content"] == "World"
