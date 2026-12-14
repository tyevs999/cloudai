"""Tests for cloudai.config."""

import pytest
import yaml

from cloudai.config import (
    DEFAULTS,
    config_path,
    load_config,
    save_config,
    set_config_value,
)


def test_load_creates_default_file(tmp_path):
    """Loading config when no file exists should create one with defaults."""
    cfg = load_config(base=tmp_path)
    assert cfg == DEFAULTS
    assert config_path(tmp_path).exists()


def test_load_returns_defaults_content(tmp_path):
    cfg = load_config(base=tmp_path)
    assert cfg["provider"] == "groq"
    assert cfg["model"] == "llama3-8b-8192"
    assert cfg["system_prompt"] == ""
    assert cfg["stream"] is True


def test_load_reads_existing_file(tmp_path):
    """Existing file values should be used instead of defaults."""
    path = config_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        yaml.dump({"provider": "gemini", "model": "gemini-1.5-flash"}, fh)

    cfg = load_config(base=tmp_path)
    assert cfg["provider"] == "gemini"
    assert cfg["model"] == "gemini-1.5-flash"
    # Missing keys should be filled from defaults
    assert cfg["system_prompt"] == ""
    assert cfg["stream"] is True


def test_save_and_reload(tmp_path):
    custom = {**DEFAULTS, "provider": "gemini", "model": "gemini-1.5-pro"}
    save_config(custom, base=tmp_path)
    cfg = load_config(base=tmp_path)
    assert cfg["provider"] == "gemini"
    assert cfg["model"] == "gemini-1.5-pro"


def test_set_config_value_string(tmp_path):
    load_config(base=tmp_path)  # create file
    set_config_value("provider", "gemini", base=tmp_path)
    cfg = load_config(base=tmp_path)
    assert cfg["provider"] == "gemini"


def test_set_config_value_bool_true(tmp_path):
    load_config(base=tmp_path)
    set_config_value("stream", "false", base=tmp_path)
    cfg = load_config(base=tmp_path)
    assert cfg["stream"] is False


def test_set_config_value_bool_variations(tmp_path):
    load_config(base=tmp_path)
    for truthy in ("true", "True", "1", "yes"):
        set_config_value("stream", truthy, base=tmp_path)
        assert load_config(base=tmp_path)["stream"] is True
    for falsy in ("false", "False", "0", "no"):
        set_config_value("stream", falsy, base=tmp_path)
        assert load_config(base=tmp_path)["stream"] is False


def test_set_config_invalid_key(tmp_path):
    with pytest.raises(KeyError, match="Unknown config key"):
        set_config_value("nonexistent", "value", base=tmp_path)


def test_set_config_invalid_bool(tmp_path):
    load_config(base=tmp_path)
    with pytest.raises(ValueError, match="Invalid boolean"):
        set_config_value("stream", "maybe", base=tmp_path)
