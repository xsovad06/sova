"""Tests for the optional Headroom prompt compression module and its config."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from sova.config.models import HeadroomConfig, ProjectConfig
from sova.llm import compression


def _config(*, enabled: bool = True, min_chars: int = 10) -> ProjectConfig:
    return ProjectConfig(compression=HeadroomConfig(enabled=enabled, min_chars=min_chars))


# compress: passthrough paths


def test_compress_passthrough_when_unavailable() -> None:
    text = "x" * 1000
    with (
        patch.object(compression, "_HEADROOM_AVAILABLE", False),
        patch.object(compression, "load_config") as mock_load,
    ):
        assert compression.compress(text) == text
    # No config read needed when the package is missing.
    mock_load.assert_not_called()


def test_compress_passthrough_when_disabled() -> None:
    text = "x" * 1000
    fake = MagicMock()
    with (
        patch.object(compression, "_HEADROOM_AVAILABLE", True),
        patch.object(compression, "headroom_compression", fake, create=True),
        patch.object(compression, "load_config", return_value=_config(enabled=False)),
    ):
        assert compression.compress(text) == text
    fake.compress.assert_not_called()


def test_compress_empty_string_passthrough() -> None:
    fake = MagicMock()
    with (
        patch.object(compression, "_HEADROOM_AVAILABLE", True),
        patch.object(compression, "headroom_compression", fake, create=True),
        patch.object(compression, "load_config", return_value=_config(min_chars=500)),
    ):
        assert compression.compress("") == ""
    fake.compress.assert_not_called()


# compress: happy path


def test_compress_happy_path_returns_compressed() -> None:
    text = "x" * 1000
    fake = MagicMock()
    result = MagicMock()
    result.compressed = "compressed"
    fake.compress.return_value = result
    with (
        patch.object(compression, "_HEADROOM_AVAILABLE", True),
        patch.object(compression, "headroom_compression", fake, create=True),
        patch.object(compression, "load_config", return_value=_config(min_chars=10)),
    ):
        assert compression.compress(text, content_type="json") == "compressed"
    fake.compress.assert_called_once_with(text, content_type="json")


# compress: graceful degradation on Headroom failure


def test_compress_returns_input_when_headroom_raises() -> None:
    text = "x" * 1000
    fake = MagicMock()
    fake.compress.side_effect = RuntimeError("boom")
    with (
        patch.object(compression, "_HEADROOM_AVAILABLE", True),
        patch.object(compression, "headroom_compression", fake, create=True),
        patch.object(compression, "load_config", return_value=_config()),
    ):
        assert compression.compress(text) == text


# HeadroomConfig


def test_headroom_config_defaults() -> None:
    cfg = HeadroomConfig()
    assert cfg.enabled is False
    assert cfg.min_chars == 500


# settings_meta registration


# Environment overrides
