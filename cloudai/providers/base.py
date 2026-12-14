"""Abstract base class for AI providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator


class Provider(ABC):
    """Abstract provider interface.

    All providers must implement:
      - ``name`` property
      - ``chat(messages, stream)`` method

    Messages are a list of dicts:
        [{"role": "user"|"assistant"|"system", "content": "..."}]

    When ``stream=True``, ``chat`` yields string chunks as they arrive.
    When ``stream=False``, ``chat`` returns a single complete string.
    """

    def __init__(self, model: str, system_prompt: str = "") -> None:
        self._model = model
        self._system_prompt = system_prompt

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""

    @property
    def model(self) -> str:
        return self._model

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str) -> None:
        self._system_prompt = value

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        stream: bool = True,
    ) -> str | Iterator[str]:
        """Send messages and return a response.

        Args:
            messages: Conversation history including the new user message.
            stream: If True, yield chunks; if False, return full string.

        Returns:
            A complete response string when ``stream=False``, or an iterator
            of string chunks when ``stream=True``.
        """
