"""Tests for protected paths reviewer verdict capping."""

from __future__ import annotations

import pytest

from sova.core.review.comments import (
    _make_protected_path_finding,
)
from sova.roles.reviewer import _check_protected_paths


class TestCheckProtectedPaths:
    def test_empty_config_returns_empty(self) -> None:
        assert _check_protected_paths(["src/main.py"], []) == []

    def test_no_files_returns_empty(self) -> None:
        assert _check_protected_paths([], [".github/"]) == []

    def test_directory_prefix_match(self) -> None:
        files = ["src/main.py", ".github/workflows/ci.yml", "README.md"]
        result = _check_protected_paths(files, [".github/"])
        assert result == [".github/workflows/ci.yml"]


class TestMakeProtectedPathFinding:
    def test_single_file(self) -> None:
        finding = _make_protected_path_finding([".github/workflows/ci.yml"])
        assert finding.severity == 1
        assert finding.category == "protected-path"
        assert finding.file == ".github/workflows/ci.yml"
        assert "Human approval required" in finding.description


class TestMakeProtectedPathFindingValidation:
    def test_empty_list_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            _make_protected_path_finding([])
