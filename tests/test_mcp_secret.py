"""The MCP and A2A token signing secret: never empty or short, and written so a crash cannot leave a broken file."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sova.runs import mcp_token
from sova.runs.mcp_token import (
    MIN_SECRET_LENGTH,
    generate_mcp_token,
    get_or_generate_secret,
    validate_mcp_token,
)


def _cfg(token_secret: str = "") -> SimpleNamespace:
    return SimpleNamespace(mcp=SimpleNamespace(token_secret=token_secret))


def _secret_file(project: Path) -> Path:
    return project / ".claude" / "mcp_secret"


@pytest.fixture
def no_configured_secret():
    with patch.object(mcp_token, "load_config", return_value=_cfg()):
        yield


@pytest.mark.usefixtures("no_configured_secret")
class TestStoredSecret:
    def test_first_call_persists_a_private_secret(self, tmp_path: Path) -> None:
        secret = get_or_generate_secret(tmp_path)

        stored = _secret_file(tmp_path)
        assert stored.read_text(encoding="utf-8") == secret
        assert len(secret) >= MIN_SECRET_LENGTH
        assert stat.S_IMODE(stored.stat().st_mode) == 0o600

    def test_a_valid_stored_secret_is_reused(self, tmp_path: Path) -> None:
        first = get_or_generate_secret(tmp_path)

        assert get_or_generate_secret(tmp_path) == first

    @pytest.mark.parametrize("stored", ["", "\n", "short-but-not-empty"])
    def test_an_empty_or_short_stored_secret_is_regenerated(self, tmp_path: Path, stored: str) -> None:
        path = _secret_file(tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text(stored, encoding="utf-8")

        secret = get_or_generate_secret(tmp_path)

        assert len(secret) >= MIN_SECRET_LENGTH
        assert path.read_text(encoding="utf-8") == secret
        assert stat.S_IMODE(path.stat().st_mode) == 0o600

    def test_a_failed_write_leaves_no_partial_file(self, tmp_path: Path) -> None:
        """The secret is written to a temp file and moved into place, so a crash mid-write leaves nothing."""
        real_fdopen = os.fdopen

        def failing_fdopen(fd: int, *args: object, **kwargs: object):
            handle = real_fdopen(fd, *args, **kwargs)
            handle.write = lambda _text: (_ for _ in ()).throw(OSError("disk full"))  # type: ignore[method-assign]
            return handle

        with patch.object(mcp_token.os, "fdopen", side_effect=failing_fdopen), pytest.raises(OSError):
            get_or_generate_secret(tmp_path)

        assert not _secret_file(tmp_path).exists()
        assert list(_secret_file(tmp_path).parent.iterdir()) == []

    def test_a_secret_another_process_stored_first_wins(self, tmp_path: Path) -> None:
        """Two processes starting at once agree on one key: the second keeps the file the first created."""
        theirs = "b" * 64
        real_link = os.link

        def link_after_a_racer(src: str, dst: str) -> None:
            Path(dst).write_text(theirs, encoding="utf-8")
            real_link(src, dst)

        with patch.object(mcp_token.os, "link", side_effect=link_after_a_racer):
            assert get_or_generate_secret(tmp_path) == theirs
        assert [p.name for p in _secret_file(tmp_path).parent.iterdir()] == ["mcp_secret"]

    def test_a_filesystem_without_hard_links_still_persists_one_secret(self, tmp_path: Path) -> None:
        """Without the persisted file every call would mint a new key, and no token would ever validate."""
        with patch.object(mcp_token.os, "link", side_effect=PermissionError("hard links not supported")):
            first = get_or_generate_secret(tmp_path)
            second = get_or_generate_secret(tmp_path)

        assert first == second
        assert _secret_file(tmp_path).read_text(encoding="utf-8") == first
        assert stat.S_IMODE(_secret_file(tmp_path).stat().st_mode) == 0o600
        assert [p.name for p in _secret_file(tmp_path).parent.iterdir()] == ["mcp_secret"]


class TestConfiguredSecret:
    def test_a_long_configured_secret_is_used(self, tmp_path: Path) -> None:
        configured = "c" * MIN_SECRET_LENGTH
        with patch.object(mcp_token, "load_config", return_value=_cfg(configured)):
            assert get_or_generate_secret(tmp_path) == configured

    def test_a_short_configured_secret_is_not_used(self, tmp_path: Path) -> None:
        with patch.object(mcp_token, "load_config", return_value=_cfg("weak")):
            secret = get_or_generate_secret(tmp_path)

        assert secret != "weak"
        assert len(secret) >= MIN_SECRET_LENGTH


class TestEmptyKeyIsRefused:
    def test_signing_with_an_empty_secret_raises(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            generate_mcp_token(1, "")

    def test_validation_refuses_an_empty_secret(self) -> None:
        token = generate_mcp_token(1, "s" * MIN_SECRET_LENGTH)

        with pytest.raises(ValueError, match="empty"):
            validate_mcp_token(token, "")

    def test_a_short_key_replaced_while_waiting_is_reused(self, tmp_path: Path) -> None:
        """Two callers that both find a short file agree on one key: the one that waited on the lock reuses it."""
        _secret_file(tmp_path).parent.mkdir(parents=True)
        _secret_file(tmp_path).write_text("short", encoding="utf-8")
        theirs = "c" * 64
        real_lock = mcp_token._secret_repair_lock

        @contextmanager
        def lock_after_a_racer(secret_file: Path) -> Iterator[None]:
            with real_lock(secret_file):
                secret_file.write_text(theirs, encoding="utf-8")  # installed while this caller waited
                yield

        with patch.object(mcp_token, "_secret_repair_lock", lock_after_a_racer):
            assert get_or_generate_secret(tmp_path) == theirs
        assert _secret_file(tmp_path).read_text(encoding="utf-8") == theirs

    def test_a_filesystem_whose_flock_fails_still_replaces_the_short_key(self, tmp_path: Path) -> None:
        _secret_file(tmp_path).parent.mkdir(parents=True)
        _secret_file(tmp_path).write_text("short", encoding="utf-8")

        with patch.object(mcp_token.fcntl, "flock", side_effect=OSError(37, "no locks")):
            secret = get_or_generate_secret(tmp_path)

        assert len(secret) >= MIN_SECRET_LENGTH
        assert _secret_file(tmp_path).read_text(encoding="utf-8") == secret

    def test_an_unpreparable_lock_directory_raises_a_path_naming_error(self, tmp_path: Path) -> None:
        (tmp_path / ".claude").write_text("a file, not a directory", encoding="utf-8")

        with pytest.raises(OSError, match="mcp_secret"):
            get_or_generate_secret(tmp_path)
