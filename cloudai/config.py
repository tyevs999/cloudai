"""Configuration management for cloudai.

Config file location: ~/.config/cloudai/config.yaml
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    "provider": "groq",
    "model": "llama3-8b-8192",
    "system_prompt": "",
    "stream": True,
}

VALID_KEYS = set(DEFAULTS.keys())

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _config_dir(base: Path | None = None) -> Path:
    """Return the config directory, creating it if necessary."""
    if base is None:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    path = base / "cloudai"
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_path(base: Path | None = None) -> Path:
    return _config_dir(base) / "config.yaml"


# ---------------------------------------------------------------------------
# Load / save
# ---------------------------------------------------------------------------


def load_config(base: Path | None = None) -> dict[str, Any]:
    """Load config from disk, creating it with defaults if absent."""
    path = config_path(base)
    if not path.exists():
        save_config(DEFAULTS.copy(), base)
        return DEFAULTS.copy()

    with path.open("r") as fh:
        data = yaml.safe_load(fh) or {}

    # Fill in any missing keys with defaults so callers always get full dict.
    merged = DEFAULTS.copy()
    merged.update(data)
    return merged


def save_config(cfg: dict[str, Any], base: Path | None = None) -> None:
    """Write config dict to disk."""
    path = config_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        yaml.dump(cfg, fh, default_flow_style=False, sort_keys=True)


def set_config_value(key: str, value: str, base: Path | None = None) -> None:
    """Set a single key in the config file, coercing types where needed."""
    if key not in VALID_KEYS:
        raise KeyError(f"Unknown config key '{key}'. Valid keys: {sorted(VALID_KEYS)}")

    cfg = load_config(base)

    # Coerce booleans
    if key == "stream":
        if value.lower() in ("true", "1", "yes"):
            cfg[key] = True
        elif value.lower() in ("false", "0", "no"):
            cfg[key] = False
        else:
            raise ValueError(f"Invalid boolean value '{value}' for key 'stream'.")
    else:
        cfg[key] = value

    save_config(cfg, base)
