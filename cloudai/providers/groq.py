"""Groq provider — uses the OpenAI-compatible API at api.groq.com."""

from __future__ import annotations

import os
from typing import Iterator

from cloudai.providers.base import Provider

_GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class GroqProvider(Provider):
    """AI provider backed by Groq's OpenAI-compatible inference API."""

    def __init__(self, model: str = "llama3-8b-8192", system_prompt: str = "") -> None:
        super().__init__(model=model, system_prompt=system_prompt)
        self._client = self._build_client()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_client():  # type: ignore[return]
        """Build and return an openai.OpenAI client pointed at Groq."""
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY environment variable is not set.\n"
                "Get a free key at https://console.groq.com/"
            )
        from openai import OpenAI  # local import so missing package → clear error

        return OpenAI(base_url=_GROQ_BASE_URL, api_key=api_key)

    def _build_messages(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """Prepend system message if one is set and not already present."""
        if self._system_prompt and (
            not messages or messages[0].get("role") != "system"
        ):
            return [{"role": "system", "content": self._system_prompt}] + messages
        return messages

    # ------------------------------------------------------------------
    # Provider interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "groq"

    def chat(
        self,
        messages: list[dict[str, str]],
        stream: bool = True,
    ) -> str | Iterator[str]:
        full_messages = self._build_messages(messages)

        if not stream:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=full_messages,  # type: ignore[arg-type]
                stream=False,
            )
            return response.choices[0].message.content or ""

        # Streaming path — return a generator
        def _stream() -> Iterator[str]:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=full_messages,  # type: ignore[arg-type]
                stream=True,
            )
            for chunk in response:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content

        return _stream()
