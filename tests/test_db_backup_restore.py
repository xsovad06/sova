"""Daily database backups, `sova db restore`, and the server's once-a-day upkeep (#1571)."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from sova.db import backup as db_backup
from sova.db.session import close_db, init_db

runner = CliRunner()


@pytest.fixture(autouse=True)
def _project_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """The suite pins SOVA_DATABASE_URL to a shared in-memory database; these tests need the project's own file."""
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)


def _make_db(path: Path, rows: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS marker (v TEXT)")
    conn.executemany("INSERT INTO marker VALUES (?)", [(r,) for r in rows])
    conn.commit()
    conn.close()
    return path


def _rows(path: Path) -> list[str]:
    conn = sqlite3.connect(path)
    try:
        return [r[0] for r in conn.execute("SELECT v FROM marker ORDER BY rowid")]
    finally:
        conn.close()


def _project_db(project: Path) -> Path:
    return project / ".claude" / "sova.db"


class TestWriteDailyBackup:
    def test_rotation_keeps_the_newest_generations_and_leaves_the_pre_migration_pair(self, tmp_path: Path) -> None:
        db = _make_db(tmp_path / "sova.db", [])
        pre_migration = [db.with_suffix(".db.bak"), db.with_suffix(".db.bak.1")]
        for path in pre_migration:
            path.write_bytes(b"pre-migration")

        for n in range(4):
            _make_db(db, [f"run-{n}"])
            newest = db_backup.write_daily_backup_sync(db, generations=3)

        assert newest == db.with_suffix(".db.daily")
        backups = db_backup.daily_backups(db)
        assert [p.name for p in backups] == ["sova.db.daily", "sova.db.daily.1", "sova.db.daily.2"]
        # Newest first: each generation holds one more row than the one before it.
        assert [len(_rows(p)) for p in backups] == [4, 3, 2]
        assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in backups)
        assert [p.read_bytes() for p in pre_migration] == [b"pre-migration", b"pre-migration"]

    def test_a_lowered_generation_count_removes_the_surplus_on_the_next_run(self, tmp_path: Path) -> None:
        db = _make_db(tmp_path / "sova.db", ["x"])
        for _ in range(5):
            db_backup.write_daily_backup_sync(db, generations=5)
        db_backup.write_daily_backup_sync(db, generations=2)

        assert [p.name for p in db_backup.daily_backups(db)] == ["sova.db.daily", "sova.db.daily.1"]

    def test_a_failed_write_keeps_every_earlier_generation(self, tmp_path: Path) -> None:
        db = _make_db(tmp_path / "sova.db", ["x"])
        for _ in range(2):
            db_backup.write_daily_backup_sync(db, generations=3)
        before = {p.name: p.read_bytes() for p in db_backup.daily_backups(db)}

        with (
            patch.object(db_backup, "_write_backup_sync", side_effect=OSError(28, "No space left on device")),
            pytest.raises(OSError),
        ):
            db_backup.write_daily_backup_sync(db, generations=3)

        assert {p.name: p.read_bytes() for p in db_backup.daily_backups(db)} == before
        assert not db.with_suffix(".db.daily.tmp").exists()

    def test_generations_below_one_are_rejected(self, tmp_path: Path) -> None:
        from pydantic import ValidationError

        from sova.config.models import ServerConfig

        with pytest.raises(ValidationError):
            ServerConfig(db_backup_generations=0)
        with pytest.raises(ValueError, match="at least 1"):
            db_backup.write_daily_backup_sync(tmp_path / "sova.db", generations=0)


class TestRunDailyBackup:
    async def test_writes_once_then_skips_while_the_newest_backup_is_under_a_day_old(self, tmp_path: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["x"])

        first = await db_backup.run_daily_backup(tmp_path, generations=7)
        second = await db_backup.run_daily_backup(tmp_path, generations=7)

        assert first == db.with_suffix(".db.daily")
        assert second is None
        assert len(db_backup.daily_backups(db)) == 1

    @pytest.mark.parametrize("age_s", [db_backup.DAILY_BACKUP_INTERVAL_SECONDS + 60, -3600])
    async def test_a_day_old_or_future_dated_backup_is_replaced(self, tmp_path: Path, age_s: int) -> None:
        """A server down for days backs up on its first pass; a clock set back does not stop backups."""
        db = _make_db(_project_db(tmp_path), ["x"])
        await db_backup.run_daily_backup(tmp_path, generations=7)
        stamp = time.time() - age_s
        os.utime(db.with_suffix(".db.daily"), (stamp, stamp))

        assert await db_backup.run_daily_backup(tmp_path, generations=7) is not None
        assert len(db_backup.daily_backups(db)) == 2

    async def test_a_missing_or_empty_database_is_skipped(self, tmp_path: Path) -> None:
        assert await db_backup.run_daily_backup(tmp_path, generations=7) is None
        assert not (tmp_path / ".claude").exists()
        _project_db(tmp_path).parent.mkdir()
        _project_db(tmp_path).touch()
        assert await db_backup.run_daily_backup(tmp_path, generations=7) is None

    async def test_a_non_sqlite_database_is_skipped(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://user:pass@localhost/sova")
        assert await db_backup.run_daily_backup(tmp_path, generations=7) is None


class TestInspectBackup:
    def test_a_symlinked_relative_path_resolves_to_the_backup_and_reads_its_revision(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backup = _make_db(tmp_path / "elsewhere" / "copy.db", ["x"])
        conn = sqlite3.connect(backup)
        conn.execute("CREATE TABLE alembic_version (version_num TEXT)")
        conn.execute("INSERT INTO alembic_version VALUES ('abc123')")
        conn.commit()
        conn.close()
        (tmp_path / "link.db").symlink_to(backup)
        monkeypatch.chdir(tmp_path)

        info = db_backup.inspect_backup(Path("link.db"))

        assert info.path == backup.resolve()
        assert info.revision == "abc123"

    @pytest.mark.parametrize("content", [None, b"not a database at all", b""])
    def test_anything_but_an_intact_sqlite_file_is_refused(self, tmp_path: Path, content: bytes | None) -> None:
        target = tmp_path / "backup.db"
        if content is None:
            target.mkdir()
        else:
            target.write_bytes(content)

        with pytest.raises(db_backup.RestoreError):
            db_backup.inspect_backup(target)

    def test_a_truncated_sqlite_file_is_refused(self, tmp_path: Path) -> None:
        db = _make_db(tmp_path / "full.db", [str(n) * 2000 for n in range(50)])
        broken = tmp_path / "broken.db"
        broken.write_bytes(db.read_bytes()[:6000])

        with pytest.raises(db_backup.RestoreError):
            db_backup.inspect_backup(broken)

    def test_an_unreadable_file_is_refused_with_the_os_reason(self, tmp_path: Path) -> None:
        backup = _make_db(tmp_path / "backup.db", ["row"])

        with (
            patch.object(Path, "open", side_effect=PermissionError(13, "Permission denied")),
            pytest.raises(db_backup.RestoreError, match="cannot be read: Permission denied"),
        ):
            db_backup.inspect_backup(backup)

    def test_a_failed_integrity_check_is_refused(self, tmp_path: Path) -> None:
        backup = _make_db(tmp_path / "backup.db", ["row"])
        conn = MagicMock()
        conn.execute.return_value.fetchone.return_value = ("row 3 missing from index",)

        with (
            patch.object(db_backup.sqlite3, "connect", return_value=conn),
            pytest.raises(db_backup.RestoreError, match="integrity check: row 3 missing from index"),
        ):
            db_backup.inspect_backup(backup)
        conn.close.assert_called_once()


class TestRestoreBackupSync:
    def test_a_failed_copy_removes_the_temporary_file_and_keeps_the_live_database(self, tmp_path: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["old"])
        tmp = db.with_name("sova.db.restore.tmp")

        def half_written(_source: Path, dest: Path, **_kwargs: bool) -> None:
            dest.write_bytes(b"partial")
            raise sqlite3.OperationalError("disk I/O error")

        with (
            patch.object(db_backup, "_write_backup_sync", side_effect=half_written),
            pytest.raises(sqlite3.OperationalError),
        ):
            db_backup.restore_backup_sync(db, backup)

        assert not tmp.exists()
        assert not db.with_suffix(".db.pre-restore").exists()
        assert _rows(db) == ["live"]

    def test_a_failed_swap_removes_the_temporary_file_and_keeps_the_live_database(self, tmp_path: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["old"])

        with (
            patch.object(db_backup.os, "replace", side_effect=OSError("cross-device link")),
            pytest.raises(OSError, match="cross-device link"),
        ):
            db_backup.restore_backup_sync(db, backup)

        assert not db.with_name("sova.db.restore.tmp").exists()
        assert _rows(db) == ["live"]
        assert _rows(db.with_suffix(".db.pre-restore")) == ["live"]

    def test_a_locked_live_database_aborts_the_restore_untouched(self, tmp_path: Path) -> None:
        """Only "not a database" takes the byte-copy path; a lock must not lose the WAL's committed rows."""
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["old"])
        real = db_backup._write_backup_sync

        def locked_live(source: Path, dest: Path, **kwargs: bool) -> None:
            if source == db:
                raise sqlite3.OperationalError("database is locked")
            real(source, dest, **kwargs)

        with (
            patch.object(db_backup, "_write_backup_sync", side_effect=locked_live),
            pytest.raises(sqlite3.OperationalError, match="locked"),
        ):
            db_backup.restore_backup_sync(db, backup)

        assert _rows(db) == ["live"]
        assert not db.with_suffix(".db.pre-restore").exists()
        assert not db.with_name("sova.db.restore.tmp").exists()

    def test_an_agent_mid_write_refuses_the_restore_and_nothing_changes(self, tmp_path: Path) -> None:
        """No server runs, but a standalone agent holds a write transaction: swapping the file would lose its writes."""
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["old"])
        holder = sqlite3.connect(db)
        try:
            holder.execute("BEGIN IMMEDIATE")
            holder.execute("INSERT INTO marker VALUES ('in-flight')")

            with pytest.raises(db_backup.RestoreError, match="in use by another process"):
                db_backup.restore_backup_sync(db, backup)
        finally:
            holder.rollback()
            holder.close()

        assert _rows(db) == ["live"]
        assert not db.with_suffix(".db.pre-restore").exists()
        assert not db.with_name("sova.db.restore.tmp").exists()

    def test_a_truncated_live_database_is_kept_as_a_byte_copy_and_restored(self, tmp_path: Path) -> None:
        """A header page count past the end of the file is SQLITE_CORRUPT, not NOTADB: still a restore case."""
        db = _make_db(_project_db(tmp_path), [f"row-{n}" for n in range(2000)])
        size = db.stat().st_size
        assert size > 8192
        with db.open("r+b") as handle:
            handle.truncate(size // 2)
        db.with_name("sova.db-wal").unlink(missing_ok=True)
        db.with_name("sova.db-shm").unlink(missing_ok=True)
        truncated = db.read_bytes()
        backup = _make_db(tmp_path / "backup.db", ["from-backup"])

        db_backup.restore_backup_sync(db, backup)

        assert _rows(db) == ["from-backup"]
        assert db.with_suffix(".db.pre-restore").read_bytes() == truncated

    def test_a_failed_housekeeping_step_does_not_fail_a_completed_restore(self, tmp_path: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["old"])

        with patch.object(db_backup, "_prune_set_aside", side_effect=OSError("iterdir failed")):
            pre_restore = db_backup.restore_backup_sync(db, backup)

        assert _rows(db) == ["old"]
        assert pre_restore is not None
        assert _rows(pre_restore) == ["live"]

    def test_three_restores_in_one_second_keep_every_earlier_state(self, tmp_path: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["original"])
        backups = [_make_db(tmp_path / f"b{n}.db", [f"backup-{n}"]) for n in range(3)]
        pre_restore = db.with_suffix(".db.pre-restore")
        # Same mtime on every pre-restore copy, so every rotation derives the same timestamp.
        for n, backup in enumerate(backups):
            db_backup.restore_backup_sync(db, backup)
            os.utime(pre_restore, (1_800_000_000, 1_800_000_000))

        assert _rows(db) == ["backup-2"]
        kept = [
            pre_restore,
            *(p for p in db.parent.glob("sova.db.pre-restore.*") if not p.name.endswith(("-wal", "-shm"))),
        ]
        assert sorted(_rows(p)[0] for p in kept) == ["backup-0", "backup-1", "original"]

    def test_a_damaged_live_database_keeps_its_wal_beside_the_byte_copy(self, tmp_path: Path) -> None:
        db = _project_db(tmp_path)
        db.parent.mkdir(parents=True)
        db.write_bytes(b"not a database" * 100)
        db.with_name("sova.db-wal").write_bytes(b"committed pages")
        backup = _make_db(tmp_path / "backup.db", ["from-backup"])

        db_backup.restore_backup_sync(db, backup)

        kept_wal = db.with_name("sova.db.pre-restore-wal")
        assert kept_wal.read_bytes() == b"committed pages"
        assert stat.S_IMODE(kept_wal.stat().st_mode) == 0o600
        assert not db.with_name("sova.db-wal").exists()
        assert _rows(db) == ["from-backup"]

    def test_a_live_wal_is_carried_into_the_pre_restore_copy(self, tmp_path: Path) -> None:
        """Committed rows left in the -wal only (an idle connection, or an agent that was killed) are kept."""
        db = _make_db(_project_db(tmp_path), ["checkpointed"])
        holder = sqlite3.connect(db)
        try:
            holder.execute("PRAGMA wal_autocheckpoint=0")
            holder.execute("INSERT INTO marker VALUES ('in-wal')")
            holder.commit()
            assert db.with_name("sova.db-wal").stat().st_size > 0
            backup = _make_db(tmp_path / "backup.db", ["from-backup"])

            db_backup.restore_backup_sync(db, backup)
        finally:
            holder.close()

        pre_restore = db.with_suffix(".db.pre-restore")
        assert _rows(pre_restore) == ["checkpointed", "in-wal"]
        assert not list(db.parent.glob("*.held"))

    def test_a_second_restore_keeps_the_first_pre_restore_copy(self, tmp_path: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["original"])
        first = _make_db(tmp_path / "first.db", ["wrong-backup"])
        second = _make_db(tmp_path / "second.db", ["right-backup"])

        db_backup.restore_backup_sync(db, first)
        db_backup.restore_backup_sync(db, second)

        assert _rows(db) == ["right-backup"]
        assert _rows(db.with_suffix(".db.pre-restore")) == ["wrong-backup"]
        older = [p for p in db.parent.glob("sova.db.pre-restore.*") if not p.name.endswith(("-wal", "-shm"))]
        assert [_rows(p) for p in older] == [["original"]]

    def test_a_failed_restore_puts_the_earlier_pre_restore_copy_back(self, tmp_path: Path) -> None:
        """The documented undo target must still exist when the next restore aborts on a locked live database."""
        db = _make_db(_project_db(tmp_path), ["original"])
        first = _make_db(tmp_path / "first.db", ["first-backup"])
        second = _make_db(tmp_path / "second.db", ["second-backup"])
        db_backup.restore_backup_sync(db, first)
        pre_restore = db.with_suffix(".db.pre-restore")
        assert _rows(pre_restore) == ["original"]
        real = db_backup._write_backup_sync

        def locked_live(source: Path, dest: Path, **kwargs: bool) -> None:
            if source == db:
                raise sqlite3.OperationalError("database is locked")
            real(source, dest, **kwargs)

        with (
            patch.object(db_backup, "_write_backup_sync", side_effect=locked_live),
            pytest.raises(sqlite3.OperationalError, match="locked"),
        ):
            db_backup.restore_backup_sync(db, second)

        assert _rows(pre_restore) == ["original"]
        assert _rows(db) == ["first-backup"]
        assert not [p for p in db.parent.glob("sova.db.pre-restore.*")]

    def test_only_the_newest_timestamped_pre_restore_copies_are_kept(self, tmp_path: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["live"])
        total = db_backup._KEPT_PRE_RESTORE_COPIES + 3
        for index in range(total):
            stamp = f"202601{index + 1:02d}T000000Z"
            (db.parent / f"sova.db.pre-restore.{stamp}").write_bytes(b"old")
            (db.parent / f"sova.db.pre-restore.{stamp}-wal").write_bytes(b"old")
        backup = _make_db(tmp_path / "backup.db", ["from-backup"])

        db_backup.restore_backup_sync(db, backup)

        kept = sorted(p.name for p in db.parent.glob("sova.db.pre-restore.*") if not p.name.endswith("-wal"))
        assert len(kept) == db_backup._KEPT_PRE_RESTORE_COPIES
        assert kept[-1] == f"sova.db.pre-restore.202601{total:02d}T000000Z"
        assert not (db.parent / "sova.db.pre-restore.20260101T000000Z-wal").exists()
        assert db.with_suffix(".db.pre-restore").exists()

    def test_the_backup_source_is_opened_read_only(self, tmp_path: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backups" / "backup.db", ["old"])
        backup.chmod(0o400)
        before = backup.read_bytes()

        db_backup.restore_backup_sync(db, backup)

        assert backup.read_bytes() == before
        assert _rows(db) == ["old"]

    async def test_restore_backup_refuses_a_non_sqlite_backend(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://user:pass@localhost/sova")

        with pytest.raises(db_backup.RestoreError, match="only supported for SQLite"):
            await db_backup.restore_backup(tmp_path, tmp_path / "backup.db")


class TestClassifyRevision:
    def test_head_older_newer_and_unversioned(self) -> None:
        from alembic.config import Config
        from alembic.script import ScriptDirectory

        script = ScriptDirectory.from_config(Config(str(Path(db_backup.__file__).parent / "alembic.ini")))
        head = script.get_current_head()
        older = next(rev.revision for rev in script.walk_revisions() if rev.revision != head)

        assert db_backup.classify_revision(head) == "head"
        assert db_backup.classify_revision(older) == "older"
        assert db_backup.classify_revision("ffffffffffff") == "newer"
        assert db_backup.classify_revision(None) == "unversioned"


class TestRestoreCommand:
    @staticmethod
    def _invoke(*args: str, confirm: bool = True):
        """Run ``sova db restore``. The fixtures are marker-only files with no migration history, which the command
        asks ``--yes`` for, so it is passed unless a test is about that confirmation."""
        from sova.cli.app import app

        return runner.invoke(app, ["db", "restore", *args, *(["--yes"] if confirm else [])])

    @pytest.fixture
    def no_server(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """No PID file anywhere and nothing listening: the real server check runs against controlled inputs.

        Returns the hub's PID directory, so a test can put a live PID there.
        """
        pid_dir = tmp_path / "global-pids"
        monkeypatch.setattr("sova.scheduler.server._DEFAULT_PID_DIR", pid_dir)
        monkeypatch.setattr("sova.scheduler.server._is_port_listening", lambda *_args, **_kwargs: False)
        return pid_dir

    def test_backup_modify_restore_round_trip(self, tmp_path: Path, no_server: Path) -> None:
        from sova.cli.app import app

        asyncio.run(init_db(project_dir=tmp_path))
        asyncio.run(close_db())
        db = _project_db(tmp_path)
        _make_db(db, ["kept"])

        backed_up = runner.invoke(app, ["db", "backup", "--project", str(tmp_path)])
        assert backed_up.exit_code == 0, backed_up.output
        _make_db(db, ["lost"])
        db.with_name("sova.db-shm").write_bytes(b"stale")

        result = self._invoke(str(db.with_suffix(".db.manual")), "--project", str(tmp_path))

        assert result.exit_code == 0, result.output
        assert _rows(db) == ["kept"]
        assert _rows(db.with_suffix(".db.pre-restore")) == ["kept", "lost"]
        assert stat.S_IMODE(db.stat().st_mode) == 0o600
        assert not db.with_name("sova.db-wal").exists()
        assert not db.with_name("sova.db-shm").exists()
        assert not db.with_name("sova.db.restore.tmp").exists()
        # The restored file is still a database the app opens and migrates.
        asyncio.run(init_db(project_dir=tmp_path))
        asyncio.run(close_db())

    def test_an_older_daily_generation_round_trips_through_restore(self, tmp_path: Path, no_server: Path) -> None:
        asyncio.run(init_db(project_dir=tmp_path))
        asyncio.run(close_db())
        db = _project_db(tmp_path)
        _make_db(db, ["first"])
        db_backup.write_daily_backup_sync(db, generations=3)
        _make_db(db, ["second"])
        db_backup.write_daily_backup_sync(db, generations=3)
        _make_db(db, ["third"])
        older = db.with_suffix(".db.daily.1")
        assert _rows(older) == ["first"]

        result = self._invoke(str(older), "--project", str(tmp_path))

        assert result.exit_code == 0, result.output
        assert _rows(db) == ["first"]
        assert _rows(db.with_suffix(".db.pre-restore")) == ["first", "second", "third"]
        assert stat.S_IMODE(db.stat().st_mode) == 0o600
        # The restored file is still a database the app opens and migrates.
        asyncio.run(init_db(project_dir=tmp_path))
        asyncio.run(close_db())

    def test_the_pre_restore_copy_can_itself_be_restored(self, tmp_path: Path, no_server: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["original"])
        backup = _make_db(tmp_path / "backup.db", ["from-backup"])
        assert self._invoke(str(backup), "--project", str(tmp_path)).exit_code == 0

        result = self._invoke(str(db.with_suffix(".db.pre-restore")), "--project", str(tmp_path))

        assert result.exit_code == 0, result.output
        assert _rows(db) == ["original"]

    @pytest.mark.parametrize("where", ["project_pid", "hub_pid", "port"])
    def test_refuses_while_a_server_is_running(
        self, tmp_path: Path, no_server: Path, monkeypatch: pytest.MonkeyPatch, where: str
    ) -> None:
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["old"])
        if where == "project_pid":
            (db.parent / "sova-server.pid").write_text(str(os.getpid()), encoding="utf-8")
        elif where == "hub_pid":
            no_server.mkdir()
            (no_server / "sova-server.pid").write_text(str(os.getpid()), encoding="utf-8")
        else:
            monkeypatch.setattr("sova.scheduler.server._is_port_listening", lambda *_args, **_kwargs: True)

        result = self._invoke(str(backup), "--project", str(tmp_path))

        assert result.exit_code == 1
        assert "server is running" in result.output
        assert (f"PID {os.getpid()}" in result.output) is (where != "port")
        assert _rows(db) == ["live"]

    def test_a_damaged_database_still_gets_the_real_server_check(self, tmp_path: Path, no_server: Path) -> None:
        """The damaged-database case the command exists for: the real config load and PID lookup run, no patch."""
        from sova.cli.commands.db import _running_server_pid

        db = _project_db(tmp_path)
        db.parent.mkdir(parents=True)
        db.write_bytes(b"not a database" * 100)

        assert _running_server_pid(tmp_path) is None
        (db.parent / "sova-server.pid").write_text(str(os.getpid()), encoding="utf-8")
        assert _running_server_pid(tmp_path) == os.getpid()

    def test_the_pid_lookup_accepts_no_config(self, tmp_path: Path, no_server: Path) -> None:
        """``_running_server_pid`` passes ``config=None`` when the config cannot load; the default paths apply."""
        from sova.scheduler.server import locate_running_server

        (tmp_path / ".claude").mkdir()
        assert locate_running_server(None, tmp_path, False, fallback=True) == (False, None)
        no_server.mkdir()
        (no_server / "sova-server.pid").write_text(str(os.getpid()), encoding="utf-8")
        assert locate_running_server(None, tmp_path, False, fallback=True) == (True, os.getpid())

    def test_a_backup_from_a_newer_schema_needs_yes(self, tmp_path: Path, no_server: Path) -> None:
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["newer"])
        conn = sqlite3.connect(backup)
        conn.execute("CREATE TABLE alembic_version (version_num TEXT)")
        conn.execute("INSERT INTO alembic_version VALUES ('ffffffffffff')")
        conn.commit()
        conn.close()

        refused = self._invoke(str(backup), "--project", str(tmp_path), confirm=False)
        assert refused.exit_code == 1
        assert "newer SOVA" in refused.output
        assert _rows(db) == ["live"]

        accepted = self._invoke(str(backup), "--project", str(tmp_path))
        assert accepted.exit_code == 0, accepted.output
        assert _rows(db) == ["newer"]

    def test_a_file_with_no_migration_history_needs_yes(self, tmp_path: Path, no_server: Path) -> None:
        """Some other application's SQLite file must not replace the SOVA database without a warning."""
        db = _make_db(_project_db(tmp_path), ["live"])
        stranger = _make_db(tmp_path / "other-app.db", ["not-sova"])

        refused = self._invoke(str(stranger), "--project", str(tmp_path), confirm=False)

        assert refused.exit_code == 1
        assert "no SOVA migration history" in refused.output
        assert "--yes" in refused.output
        assert _rows(db) == ["live"]
        accepted = self._invoke(str(stranger), "--project", str(tmp_path), confirm=True)
        assert accepted.exit_code == 0, accepted.output
        assert _rows(db) == ["not-sova"]

    def test_a_locked_live_database_aborts_cleanly_with_the_live_rows_intact(
        self, tmp_path: Path, no_server: Path
    ) -> None:
        """The agent-holds-the-file case: no traceback, exit 1, and the live database is not replaced."""
        db = _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["old"])
        real_write = db_backup._write_backup_sync

        def write(source: Path, dest: Path, **kwargs: object) -> None:
            if source == db:
                raise sqlite3.OperationalError("database is locked")
            real_write(source, dest, **kwargs)

        with patch.object(db_backup, "_write_backup_sync", side_effect=write):
            result = self._invoke(str(backup), "--project", str(tmp_path))

        assert result.exit_code == 1
        assert "Cannot restore" in result.output
        assert "OperationalError" in result.output
        assert "Traceback" not in result.output
        assert _rows(db) == ["live"]
        assert not db.with_name("sova.db.restore.tmp").exists()

    def test_the_pid_lookup_survives_a_config_that_cannot_load(self, tmp_path: Path, no_server: Path) -> None:
        """The damaged-database case: ``load_config`` raises, and the real ``locate_running_server`` gets None."""
        from sova.cli.commands.db import _running_server_pid

        (tmp_path / ".claude").mkdir()
        with patch("sova.cli.commands.db.load_config", side_effect=RuntimeError("damaged database")):
            assert _running_server_pid(tmp_path) is None
            (tmp_path / ".claude" / "sova-server.pid").write_text(str(os.getpid()), encoding="utf-8")
            assert _running_server_pid(tmp_path) == os.getpid()

    def test_a_backup_from_an_older_schema_says_the_next_start_migrates_it(
        self, tmp_path: Path, no_server: Path
    ) -> None:
        _make_db(_project_db(tmp_path), ["live"])
        backup = _make_db(tmp_path / "backup.db", ["older"])

        with patch.object(db_backup, "classify_revision", return_value="older"):
            result = self._invoke(str(backup), "--project", str(tmp_path))

        assert result.exit_code == 0, result.output
        assert "next server start migrates it" in result.output
        assert _rows(_project_db(tmp_path)) == ["older"]

    def test_a_damaged_live_database_is_kept_byte_for_byte_and_replaced(self, tmp_path: Path, no_server: Path) -> None:
        db = _project_db(tmp_path)
        db.parent.mkdir(parents=True)
        damaged = b"not a database" * 100
        db.write_bytes(damaged)
        backup = _make_db(tmp_path / "backup.db", ["from-backup"])

        result = self._invoke(str(backup), "--project", str(tmp_path))

        assert result.exit_code == 0, result.output
        assert _rows(db) == ["from-backup"]
        pre_restore = db.with_suffix(".db.pre-restore")
        assert pre_restore.read_bytes() == damaged
        assert stat.S_IMODE(pre_restore.stat().st_mode) == 0o600
        assert not db.with_name("sova.db.restore.tmp").exists()

    @pytest.mark.parametrize("which", ["missing", "live"])
    def test_a_missing_source_or_the_live_database_itself_is_refused(
        self, tmp_path: Path, no_server: Path, which: str
    ) -> None:
        db = _make_db(_project_db(tmp_path), ["live"])
        source = tmp_path / "nope.db" if which == "missing" else db

        result = self._invoke(str(source), "--project", str(tmp_path))

        assert result.exit_code == 1
        assert "Cannot restore" in result.output
        assert _rows(db) == ["live"]

    def test_postgres_is_reported_as_unsupported(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://user:pass@localhost/sova")

        result = self._invoke(str(tmp_path / "backup.db"), "--project", str(tmp_path))

        assert result.exit_code == 1
        assert "only supported for SQLite" in result.output


class TestDailyUpkeep:
    async def test_startup_seeds_the_feed_counter_between_the_feed_prune_and_the_resource_prune(
        self, tmp_path: Path
    ) -> None:
        from sova.config.models import ProjectConfig
        from sova.dashboard.services import maintenance_service

        order: list[str] = []

        def recorder(name: str) -> AsyncMock:
            async def record(*_args: object, **_kwargs: object) -> int:
                order.append(name)
                return 0

            return AsyncMock(side_effect=record)

        with (
            patch.object(maintenance_service, "cleanup_old_output", new=recorder("output")),
            patch.object(maintenance_service, "cleanup_old_resources", new=recorder("resources")),
            patch.object(maintenance_service, "get_feed_service") as feed,
        ):
            feed.return_value.prune_old_events = recorder("prune")
            feed.return_value.init_counter = recorder("counter")
            await maintenance_service.run_retention_cleanups(tmp_path, ProjectConfig(), seed_feed_counter=True)
            await maintenance_service.run_retention_cleanups(tmp_path, ProjectConfig())

        assert order == ["output", "prune", "counter", "resources", "output", "prune", "resources"]

    async def test_a_failed_backup_is_logged_and_retention_still_runs(self, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig
        from sova.dashboard.services import maintenance_service

        with (
            patch.object(maintenance_service, "run_daily_backup", side_effect=OSError("disk full")),
            patch.object(maintenance_service, "run_retention_cleanups", new_callable=AsyncMock) as cleanups,
            patch.object(maintenance_service, "log") as log,
        ):
            assert await maintenance_service.run_daily_upkeep(tmp_path, ProjectConfig()) is False

        assert log.warning.call_args.args[0] == "daily_backup.failed"
        assert log.warning.call_args.kwargs["exc_info"] is True
        cleanups.assert_awaited_once()

    async def test_retention_runs_once_a_day_counted_from_the_last_run(self, tmp_path: Path) -> None:
        """Startup prunes through the same helper, so the first periodic pass after it does not prune again."""
        from sova.config.models import ProjectConfig
        from sova.dashboard.services import maintenance_service

        config = ProjectConfig()
        clock = [1000.0]
        pruned: list[float] = []
        with (
            patch.object(maintenance_service.time, "monotonic", side_effect=lambda: clock[0]),
            patch.object(maintenance_service, "run_daily_backup", new_callable=AsyncMock),
            patch.object(maintenance_service, "cleanup_old_output", new_callable=AsyncMock),
            patch.object(maintenance_service, "cleanup_old_resources", new_callable=AsyncMock),
            patch.object(maintenance_service, "get_feed_service") as feed,
        ):
            feed.return_value.prune_old_events = AsyncMock(side_effect=lambda **_: pruned.append(clock[0]) or 0)
            await maintenance_service.run_retention_cleanups(tmp_path, config)  # startup
            for now in (1300.0, 1000.0 + maintenance_service.RETENTION_INTERVAL_SECONDS - 1):
                clock[0] = now
                await maintenance_service.run_daily_upkeep(tmp_path, config)
            clock[0] = 1000.0 + maintenance_service.RETENTION_INTERVAL_SECONDS
            await maintenance_service.run_daily_upkeep(tmp_path, config)

        assert pruned == [1000.0, 1000.0 + maintenance_service.RETENTION_INTERVAL_SECONDS]

    async def test_upkeep_passes_each_projects_own_generation_count(self, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig, ServerConfig
        from sova.dashboard.services import maintenance_service

        with (
            patch.object(maintenance_service, "run_daily_backup", new_callable=AsyncMock) as backup,
            patch.object(maintenance_service, "run_retention_cleanups", new_callable=AsyncMock),
        ):
            await maintenance_service.run_daily_upkeep(
                tmp_path, ProjectConfig(server=ServerConfig(db_backup_generations=3))
            )

        backup.assert_awaited_once_with(tmp_path, 3)

    async def test_a_failed_retention_is_logged_and_retried_on_the_next_pass(self, tmp_path: Path) -> None:
        from sova.config.models import ProjectConfig
        from sova.dashboard.services import maintenance_service

        with (
            patch.object(maintenance_service, "run_daily_backup", new_callable=AsyncMock),
            patch.object(maintenance_service, "cleanup_old_output", side_effect=RuntimeError("database is locked")),
            patch.object(maintenance_service, "log") as log,
        ):
            assert await maintenance_service.run_daily_upkeep(tmp_path, ProjectConfig()) is False
            assert await maintenance_service.run_daily_upkeep(tmp_path, ProjectConfig()) is False

        failures = [c for c in log.warning.call_args_list if c.args[0] == "daily_retention.failed"]
        assert len(failures) == 2
        assert failures[0].kwargs["exc_info"] is True
        log.info.assert_not_called()

    async def test_a_cleanup_reporting_failure_is_retried_on_the_next_pass(self, tmp_path: Path) -> None:
        """A helper that swallowed its error returns None: the clock stays, every helper still ran, no "done"."""
        from sova.config.models import ProjectConfig
        from sova.dashboard.services import maintenance_service

        output = AsyncMock(side_effect=[None, 3])
        resources = AsyncMock(return_value=0)
        with (
            patch.object(maintenance_service, "run_daily_backup", new_callable=AsyncMock),
            patch.object(maintenance_service, "cleanup_old_output", new=output),
            patch.object(maintenance_service, "cleanup_old_resources", new=resources),
            patch.object(maintenance_service, "get_feed_service") as feed,
            patch.object(maintenance_service, "log") as log,
        ):
            feed.return_value.prune_old_events = AsyncMock(return_value=0)
            assert await maintenance_service.run_daily_upkeep(tmp_path, ProjectConfig()) is False
            assert resources.await_count == 1
            assert log.warning.call_args.args[0] == "daily_retention.incomplete"
            log.info.assert_not_called()
            assert await maintenance_service.run_daily_upkeep(tmp_path, ProjectConfig()) is True  # prunes
            assert await maintenance_service.run_daily_upkeep(tmp_path, ProjectConfig()) is True  # nothing due

        assert output.await_count == 2
        assert log.info.call_args.args[0] == "daily_retention.done"

    @pytest.mark.parametrize("step", ["run_daily_backup", "run_retention_cleanups"])
    async def test_cancellation_is_never_swallowed(self, tmp_path: Path, step: str) -> None:
        from sova.config.models import ProjectConfig
        from sova.dashboard.services import maintenance_service

        with (
            patch.object(maintenance_service, "run_daily_backup", new_callable=AsyncMock),
            patch.object(maintenance_service, "run_retention_cleanups", new_callable=AsyncMock),
            patch.object(maintenance_service, step, side_effect=asyncio.CancelledError()),
            pytest.raises(asyncio.CancelledError),
        ):
            await maintenance_service.run_daily_upkeep(tmp_path, ProjectConfig())
