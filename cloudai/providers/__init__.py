"""Provider package for cloudai."""

from cloudai.providers.base import Provider
from cloudai.providers.groq import GroqProvider
from cloudai.providers.gemini import GeminiProvider


def get_provider(name: str, model: str, system_prompt: str = "") -> Provider:
    """Return a provider instance by name."""
    name = name.lower()
    if name == "groq":
        return GroqProvider(model=model, system_prompt=system_prompt)
    if name == "gemini":
        return GeminiProvider(model=model, system_prompt=system_prompt)
    raise ValueError(f"Unknown provider '{name}'. Choose 'groq' or 'gemini'.")
