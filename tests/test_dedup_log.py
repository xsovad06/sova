"""Tests for sova.utils.dedup_log: warn once per file version, debug on repeats."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from sova.utils.dedup_log import (
    FileVersion,
    forget,
    warn_once_per_version,
)


def _broken(tmp_path: Path, name: str = "a.json", content: bytes = b"{") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


class TestForgetting:
    def test_forget_drops_the_entry(self, tmp_path: Path) -> None:
        seen: dict[str, FileVersion] = {}
        path = _broken(tmp_path)
        warn_once_per_version(MagicMock(), "e", path, seen)

        forget(path, seen)

        assert seen == {}
