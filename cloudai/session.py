"""Session persistence for cloudai.

Sessions are stored as JSON files at:
    ~/.local/share/cloudai/sessions/<name>.json

Each session JSON contains:
    {
        "name": str,
        "provider": str,
        "model": str,
        "system_prompt": str,
        "messages": [{"role": str, "content": str}, ...]
    }
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import TypedDict


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class Message(TypedDict):
    role: str
    content: str


class Session(TypedDict):
    name: str
    provider: str
    model: str
    system_prompt: str
    messages: list[Message]


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")


def _sessions_dir(base: Path | None = None) -> Path:
    """Return the sessions directory, creating it if necessary."""
    if base is None:
        xdg = os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")
        base = Path(xdg) / "cloudai" / "sessions"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _session_path(name: str, base: Path | None = None) -> Path:
    return _sessions_dir(base) / f"{name}.json"


def _validate_name(name: str) -> None:
    if not _NAME_RE.match(name):
        raise ValueError(
            f"Invalid session name '{name}'. "
            "Use only letters, digits, hyphens, and underscores (max 64 chars)."
        )


# ---------------------------------------------------------------------------
# CRUD operations
# ---------------------------------------------------------------------------


def create_session(
    name: str,
    provider: str,
    model: str,
    system_prompt: str = "",
    base: Path | None = None,
) -> Session:
    """Create a new, empty session and persist it to disk."""
    _validate_name(name)
    path = _session_path(name, base)
    if path.exists():
        raise FileExistsError(f"Session '{name}' already exists.")

    session: Session = {
        "name": name,
        "provider": provider,
        "model": model,
        "system_prompt": system_prompt,
        "messages": [],
    }
    _write(session, path)
    return session


def load_session(name: str, base: Path | None = None) -> Session:
    """Load a session from disk by name."""
    _validate_name(name)
    path = _session_path(name, base)
    if not path.exists():
        raise FileNotFoundError(f"Session '{name}' not found.")
    with path.open("r") as fh:
        data = json.load(fh)
    # Keep only known fields to tolerate extra keys in hand-edited or future files.
    known = {"name", "provider", "model", "system_prompt", "messages"}
    filtered = {k: v for k, v in data.items() if k in known}
    # Fill required fields with safe defaults if missing.
    filtered.setdefault("name", name)
    filtered.setdefault("provider", "groq")
    filtered.setdefault("model", "llama3-8b-8192")
    filtered.setdefault("system_prompt", "")
    filtered.setdefault("messages", [])
    return Session(**filtered)  # type: ignore[misc]


def save_session(session: Session, base: Path | None = None) -> None:
    """Persist a session dict to disk."""
    _validate_name(session["name"])
    path = _session_path(session["name"], base)
    _write(session, path)


def list_sessions(base: Path | None = None) -> list[str]:
    """Return a sorted list of session names."""
    d = _sessions_dir(base)
    return sorted(p.stem for p in d.glob("*.json"))


def delete_session(name: str, base: Path | None = None) -> None:
    """Delete a session from disk."""
    _validate_name(name)
    path = _session_path(name, base)
    if not path.exists():
        raise FileNotFoundError(f"Session '{name}' not found.")
    path.unlink()


def append_message(session: Session, role: str, content: str) -> None:
    """Append a message to the session's message list (mutates in place)."""
    session["messages"].append({"role": role, "content": content})


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------


def _write(session: Session, path: Path) -> None:
    with path.open("w") as fh:
        json.dump(session, fh, indent=2, ensure_ascii=False)
