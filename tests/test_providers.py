"""Tests for the provider base interface and mock implementation."""

from __future__ import annotations

import os
from typing import Iterator

import pytest

from cloudai.providers.base import Provider


# ---------------------------------------------------------------------------
# Mock provider
# ---------------------------------------------------------------------------


class MockProvider(Provider):
    """Test double that returns a canned response."""

    RESPONSE = "Hello from mock!"

    @property
    def name(self) -> str:
        return "mock"

    def chat(
        self,
        messages: list[dict[str, str]],
        stream: bool = True,
    ) -> str | Iterator[str]:
        if stream:
            return self._stream()
        return self.RESPONSE

    def _stream(self) -> Iterator[str]:
        for word in self.RESPONSE.split():
            yield word + " "


# ---------------------------------------------------------------------------
# Interface contract tests
# ---------------------------------------------------------------------------


def test_mock_provider_name():
    p = MockProvider(model="mock-model")
    assert p.name == "mock"


def test_mock_provider_model():
    p = MockProvider(model="mock-model-7b")
    assert p.model == "mock-model-7b"


def test_mock_provider_system_prompt_default():
    p = MockProvider(model="x")
    assert p.system_prompt == ""


def test_mock_provider_system_prompt_set():
    p = MockProvider(model="x", system_prompt="You are helpful.")
    assert p.system_prompt == "You are helpful."


def test_mock_provider_system_prompt_mutable():
    p = MockProvider(model="x")
    p.system_prompt = "New prompt"
    assert p.system_prompt == "New prompt"


def test_mock_provider_chat_non_stream():
    p = MockProvider(model="x")
    result = p.chat([{"role": "user", "content": "hi"}], stream=False)
    assert isinstance(result, str)
    assert len(result) > 0


def test_mock_provider_chat_stream():
    p = MockProvider(model="x")
    result = p.chat([{"role": "user", "content": "hi"}], stream=True)
    chunks = list(result)
    assert all(isinstance(c, str) for c in chunks)
    assert "".join(chunks).strip() == MockProvider.RESPONSE


def test_mock_provider_accepts_multi_turn_messages():
    p = MockProvider(model="x")
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there!"},
        {"role": "user", "content": "How are you?"},
    ]
    result = p.chat(messages, stream=False)
    assert isinstance(result, str)


def test_provider_is_abstract():
    """Provider cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Provider(model="x")  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Conditional integration tests (skipped when keys absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not os.environ.get("GROQ_API_KEY"),
    reason="GROQ_API_KEY not set — skipping live Groq test",
)
def test_groq_provider_live():
    from cloudai.providers.groq import GroqProvider

    p = GroqProvider(model="llama3-8b-8192")
    result = p.chat([{"role": "user", "content": "Say only: hello"}], stream=False)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.skipif(
    not os.environ.get("GROQ_API_KEY"),
    reason="GROQ_API_KEY not set — skipping live Groq streaming test",
)
def test_groq_provider_live_stream():
    from cloudai.providers.groq import GroqProvider

    p = GroqProvider(model="llama3-8b-8192")
    chunks = list(p.chat([{"role": "user", "content": "Say only: hello"}], stream=True))
    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)


@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set — skipping live Gemini test",
)
def test_gemini_provider_live():
    from cloudai.providers.gemini import GeminiProvider

    p = GeminiProvider(model="gemini-1.5-flash")
    result = p.chat([{"role": "user", "content": "Say only: hello"}], stream=False)
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set — skipping live Gemini streaming test",
)
def test_gemini_provider_live_stream():
    from cloudai.providers.gemini import GeminiProvider

    p = GeminiProvider(model="gemini-1.5-flash")
    chunks = list(
        p.chat([{"role": "user", "content": "Say only: hello"}], stream=True)
    )
    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)
