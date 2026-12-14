"""Gemini provider — uses the google-genai SDK."""

from __future__ import annotations

import os
from typing import Iterator

from cloudai.providers.base import Provider


class GeminiProvider(Provider):
    """AI provider backed by Google Gemini via the google-genai SDK."""

    def __init__(self, model: str = "gemini-1.5-flash", system_prompt: str = "") -> None:
        super().__init__(model=model, system_prompt=system_prompt)
        self._client = self._build_client()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_client():
        """Build and return a google.genai.Client."""
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY environment variable is not set.\n"
                "Get a free key at https://aistudio.google.com/app/apikey"
            )
        from google import genai  # local import for clear error on missing package

        return genai.Client(api_key=api_key)

    def _make_chat(self):
        """Create a fresh Gemini chat session with the current system prompt."""
        from google.genai import types

        config = None
        if self._system_prompt:
            config = types.GenerateContentConfig(
                system_instruction=self._system_prompt
            )
        return self._client.chats.create(model=self._model, config=config)

    @staticmethod
    def _convert_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Strip system messages (handled via config) and return user/assistant only."""
        return [m for m in messages if m["role"] in ("user", "assistant")]

    # ------------------------------------------------------------------
    # Provider interface
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        return "gemini"

    def chat(
        self,
        messages: list[dict[str, str]],
        stream: bool = True,
    ) -> str | Iterator[str]:
        """Send the full conversation history and get a response.

        Gemini's chat SDK is stateful per session object, so we replay the
        full history by creating a new chat and feeding prior turns via the
        history, then sending the last user message.
        """
        from google.genai import types

        filtered = self._convert_messages(messages)
        if not filtered or filtered[-1]["role"] != "user":
            raise ValueError("Last message must be a user message.")

        last_user_msg = filtered[-1]["content"]
        history = filtered[:-1]

        # Build history entries in Gemini format
        gemini_history = []
        for m in history:
            role = "user" if m["role"] == "user" else "model"
            gemini_history.append(
                types.Content(
                    role=role,
                    parts=[types.Part(text=m["content"])],
                )
            )

        config = None
        if self._system_prompt:
            config = types.GenerateContentConfig(
                system_instruction=self._system_prompt
            )

        chat = self._client.chats.create(
            model=self._model,
            config=config,
            history=gemini_history if gemini_history else None,
        )

        if not stream:
            response = chat.send_message(last_user_msg)
            return response.text or ""

        def _stream() -> Iterator[str]:
            for chunk in chat.send_message_stream(last_user_msg):
                if chunk.text:
                    yield chunk.text

        return _stream()
