"""Tests for sova.utils.files: UTF-8 file reading helpers."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from sova.utils.files import read_text_or_none


class TestReadTextOrNone:
    def test_newline_empty_keeps_line_endings(self, tmp_path: Path) -> None:
        path = tmp_path / "file.txt"
        path.write_bytes(b"one\r\ntwo\n")
        assert read_text_or_none(path, newline="") == "one\r\ntwo\n"


class TestWriteTextAtomic:
    def test_the_descriptor_is_closed_and_the_temp_file_removed_when_fdopen_fails(self, tmp_path: Path) -> None:
        from sova.utils import files
        from sova.utils.files import write_text_atomic

        opened: list[int] = []
        closed: list[int] = []
        real_open, real_close = os.open, os.close

        def spy_open(*args: object, **kwargs: object) -> int:
            fd = real_open(*args, **kwargs)
            opened.append(fd)
            return fd

        def spy_close(fd: int) -> None:
            closed.append(fd)
            real_close(fd)

        with (
            patch.object(files.os, "open", spy_open),
            patch.object(files.os, "close", spy_close),
            patch.object(files.os, "fdopen", side_effect=ValueError("bad mode")),
        ):
            with pytest.raises(ValueError, match="bad mode"):
                write_text_atomic(tmp_path / "out.json", "x")

        assert opened and closed == opened
        assert list(tmp_path.iterdir()) == []

    def test_the_content_is_synced_before_the_rename(self, tmp_path: Path) -> None:
        from sova.utils import files
        from sova.utils.files import write_text_atomic

        order: list[str] = []
        real_fsync, real_replace = os.fsync, os.replace

        def spy_fsync(fd: int) -> None:
            order.append("fsync")
            real_fsync(fd)

        def spy_replace(src: Path, dst: Path) -> None:
            order.append("replace")
            real_replace(src, dst)

        with patch.object(files.os, "fsync", spy_fsync), patch.object(files.os, "replace", spy_replace):
            write_text_atomic(tmp_path / "out.json", "x")

        assert order == ["fsync", "replace"]

    def test_a_new_file_follows_the_umask_like_write_text(self, tmp_path: Path) -> None:
        """mkstemp's fixed 0600 would hide a new handoff from another local reader of agent-control/."""
        import os
        import stat

        from sova.utils.files import write_text_atomic

        old_umask = os.umask(0o022)
        try:
            write_text_atomic(tmp_path / "open.json", "x")
            os.umask(0o077)
            write_text_atomic(tmp_path / "private.json", "x")
        finally:
            os.umask(old_umask)

        assert stat.S_IMODE((tmp_path / "open.json").stat().st_mode) == 0o644
        assert stat.S_IMODE((tmp_path / "private.json").stat().st_mode) == 0o600


class TestRemoveStaleTempFiles:
    def test_removes_old_temp_files_and_keeps_fresh_ones(self, tmp_path: Path) -> None:
        import os
        import time

        from sova.utils.files import remove_stale_temp_files

        stale = tmp_path / ".handoff-1.json.aaaa.tmp"
        fresh = tmp_path / ".handoff-2.json.bbbb.tmp"
        stale.write_text("x", encoding="utf-8")
        fresh.write_text("x", encoding="utf-8")
        old = time.time() - 3600
        os.utime(stale, (old, old))

        assert remove_stale_temp_files(tmp_path, ".handoff*.tmp") == 1

        assert not stale.exists()
        assert fresh.exists()

    def test_a_missing_directory_removes_nothing(self, tmp_path: Path) -> None:
        from sova.utils.files import remove_stale_temp_files

        assert remove_stale_temp_files(tmp_path / "absent", ".handoff*.tmp") == 0
