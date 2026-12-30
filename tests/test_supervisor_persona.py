"""Tests for sova.supervisor.persona: supervisor persona file management."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from sova.supervisor.persona import (
    DEFAULT_SUPERVISOR_PERSONA,
    PERSONA_FILENAME,
    _get_persona_path,
    ensure_persona_exists,
    get_persona_info,
    load_persona,
)

# ---------------------------------------------------------------------------
# _get_persona_path
# ---------------------------------------------------------------------------


class TestGetPersonaPath:
    def test_default_path(self) -> None:
        path = _get_persona_path()
        assert path.name == PERSONA_FILENAME
        assert ".config/sova" in str(path)


# ---------------------------------------------------------------------------
# ensure_persona_exists
# ---------------------------------------------------------------------------


class TestEnsurePersonaExists:
    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "deep" / "nested" / "persona.md"
        ensure_persona_exists(str(persona_path))
        assert persona_path.parent.exists()
        assert persona_path.exists()

    def test_does_not_overwrite_existing(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "persona.md"
        custom_content = "# My Custom Supervisor Persona\n"
        persona_path.write_text(custom_content, encoding="utf-8")

        ensure_persona_exists(str(persona_path))
        assert persona_path.read_text(encoding="utf-8") == custom_content

    def test_handles_permission_error(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "readonly" / "persona.md"
        with patch("sova.supervisor.persona.Path.mkdir", side_effect=OSError("Permission denied")):
            result = ensure_persona_exists(str(persona_path))
        assert result == persona_path


# ---------------------------------------------------------------------------
# load_persona
# ---------------------------------------------------------------------------


class TestLoadPersona:
    def test_loads_file_content(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "persona.md"
        content = "# Custom Supervisor Persona\nBe aggressive."
        persona_path.write_text(content, encoding="utf-8")

        result = load_persona(str(persona_path))
        assert result == content

    def test_returns_default_when_missing(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "nonexistent.md"
        result = load_persona(str(persona_path))
        assert result == DEFAULT_SUPERVISOR_PERSONA

    def test_returns_default_when_empty(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "persona.md"
        persona_path.write_text("", encoding="utf-8")

        result = load_persona(str(persona_path))
        assert result == DEFAULT_SUPERVISOR_PERSONA

    def test_returns_default_on_permission_error(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "persona.md"
        persona_path.write_text("content", encoding="utf-8")

        with patch.object(Path, "read_text", side_effect=OSError("Permission denied")):
            result = load_persona(str(persona_path))
        assert result == DEFAULT_SUPERVISOR_PERSONA


# ---------------------------------------------------------------------------
# get_persona_info
# ---------------------------------------------------------------------------


class TestGetPersonaInfo:
    def test_returns_info_for_existing_file(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "persona.md"
        content = "# My Supervisor Persona\nCustom content."
        persona_path.write_text(content, encoding="utf-8")

        info = get_persona_info(str(persona_path))
        assert info["path"] == str(persona_path)
        assert info["exists"] is True
        assert info["is_default"] is False
        assert info["content"] == content

    def test_returns_info_for_missing_file(self, tmp_path: Path) -> None:
        persona_path = tmp_path / "nonexistent.md"

        info = get_persona_info(str(persona_path))
        assert info["exists"] is False
        assert info["is_default"] is True
        assert info["content"] == DEFAULT_SUPERVISOR_PERSONA


# ---------------------------------------------------------------------------
# API endpoint tests
# ---------------------------------------------------------------------------
