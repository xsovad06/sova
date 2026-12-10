"""Tests for sova.cli._project.resolve_cli_project."""

from __future__ import annotations

from pathlib import Path

import pytest

from sova.cli._project import resolve_cli_project


def test_explicit_project_is_returned_resolved(tmp_path: Path) -> None:
    assert resolve_cli_project(tmp_path) == tmp_path.resolve()


def test_relative_project_is_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "proj").mkdir()
    monkeypatch.chdir(tmp_path)

    assert resolve_cli_project(Path("proj")) == (tmp_path / "proj").resolve()


def test_no_project_falls_back_to_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    assert resolve_cli_project(None) == tmp_path.resolve()
