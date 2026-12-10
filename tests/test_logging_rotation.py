"""Tests for log rotation in sova.utils.logging."""

from __future__ import annotations

import ast
import errno
import logging
import logging.handlers
import time
from pathlib import Path
from typing import IO

import pytest
import structlog
from structlog.testing import capture_logs

from tests.conftest import configure_test_logging

try:
    import fcntl
except ImportError:  # non-POSIX: the lock tests need flock
    fcntl = None  # type: ignore[assignment]

needs_flock = pytest.mark.skipif(fcntl is None, reason="fcntl.flock is POSIX-only")
REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def log_dir(tmp_path: Path) -> Path:
    """Create a temporary log directory."""
    log_path = tmp_path / "logs"
    log_path.mkdir()
    return log_path


@pytest.fixture(autouse=True)
def cleanup_logging():
    """Clean up logging handlers, rotation locks and the test structlog config between tests."""
    from sova.utils.logging import _release_rotation_locks

    # Clear all handlers before test
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        if hasattr(handler, "close"):
            handler.close()

    yield

    # Clear all handlers after test
    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        if hasattr(handler, "close"):
            handler.close()
    # A rotate=True setup_logging() holds its log's rotation lock for the process's lifetime.
    _release_rotation_locks()

    # Every test here calls production setup_logging() unpatched, which
    # reconfigures structlog process-wide: filtering at INFO, plus a
    # _FileLogProcessor bound to the handler just closed above. The session
    # fixture in conftest.py cannot reinstate its own configuration, so
    # without this every test ordered after this module (on this xdist
    # worker) would silently drop debug events. The restore only reaches
    # loggers that re-read the config on each call: production setup_logging()
    # sets cache_logger_on_first_use, so a logger whose very first use lands
    # inside one of these tests stays frozen at INFO for the rest of the
    # process. The one test here that logs uses fresh loggers it never reuses.
    configure_test_logging()


class TestTestLoggingConfiguration:
    """Guard the conftest structlog config these tests depend on for their own restore."""

    def test_capture_logs_sees_an_already_used_logger_after_a_reconfigure(self) -> None:
        """A re-applied config must reach loggers that were already used once.

        ``configure_test_logging()`` is re-applied by this module's teardown and
        installs a fresh processor list each time. With
        ``cache_logger_on_first_use`` on, a logger that has been used once is
        frozen against the list it saw then, so neither the restore nor
        ``capture_logs()`` (which swaps the *configured* list in place) reaches
        it again, and the loss is silent: no error, just no events.
        """
        configure_test_logging()
        log = structlog.get_logger(component="reconfigure-probe")
        log.debug("first use")

        configure_test_logging()

        with capture_logs() as entries:
            log.debug("probe")

        assert [entry["event"] for entry in entries] == ["probe"]


class TestLogRotation:
    """Test log file rotation with RotatingFileHandler."""

    def test_setup_logging_with_rotating_handler(self, log_dir: Path) -> None:
        """setup_logging(rotate=True) uses a RotatingFileHandler when log_file is provided."""
        from sova.utils.logging import setup_logging

        log_file = log_dir / "sova.log"
        setup_logging(log_file=log_file, rotate=True, max_bytes=1024, backup_count=3)

        # Verify the handler is a RotatingFileHandler
        root = logging.getLogger()
        rotating_handlers = [h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
        assert len(rotating_handlers) >= 1

        handler = rotating_handlers[0]
        assert handler.maxBytes == 1024
        assert handler.backupCount == 3
        assert str(log_file) in str(handler.baseFilename)

    def test_setup_logging_without_log_file(self) -> None:
        """setup_logging() without log_file does not create a RotatingFileHandler."""
        from sova.utils.logging import setup_logging

        setup_logging()

        root = logging.getLogger()
        rotating_handlers = [h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
        assert len(rotating_handlers) == 0

    def test_log_file_created_in_parent_dir(self, log_dir: Path) -> None:
        """setup_logging() creates parent directories for log_file."""
        from sova.utils.logging import setup_logging

        nested_log = log_dir / "nested" / "dir" / "sova.log"
        setup_logging(log_file=nested_log)

        assert nested_log.parent.exists()
        assert nested_log.exists()

    def test_rotating_handler_properties(self, log_dir: Path) -> None:
        """RotatingFileHandler is configured with correct properties."""
        from sova.utils.logging import setup_logging

        log_file = log_dir / "sova.log"
        setup_logging(log_file=log_file, rotate=True, max_bytes=2048, backup_count=7)

        root = logging.getLogger()
        rotating_handlers = [h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
        assert len(rotating_handlers) >= 1

        handler = rotating_handlers[0]
        assert handler.maxBytes == 2048
        assert handler.backupCount == 7

    def test_default_max_bytes_and_backup_count(self, log_dir: Path) -> None:
        """setup_logging() uses default values when not provided."""
        from sova.utils.logging import setup_logging

        log_file = log_dir / "sova.log"
        setup_logging(log_file=log_file, rotate=True)

        root = logging.getLogger()
        rotating_handlers = [h for h in root.handlers if isinstance(h, logging.handlers.RotatingFileHandler)]
        assert len(rotating_handlers) >= 1

        handler = rotating_handlers[0]
        # Default values from ServerConfig
        assert handler.maxBytes == 10_485_760  # 10 MB
        assert handler.backupCount == 5


class TestRotationKwargs:
    """rotation_kwargs() is the one place a configured rotation limit is translated."""

    def test_forwards_configured_values(self) -> None:
        from sova.utils.logging import rotation_kwargs

        assert rotation_kwargs(1024, 2) == {"max_bytes": 1024, "backup_count": 2}

    def test_omits_zero_so_setup_logging_defaults_apply(self) -> None:
        """maxBytes=0 never rolls over, so 0 must mean "use the default", not "never rotate"."""
        from sova.utils.logging import rotation_kwargs

        assert rotation_kwargs(0, 0) == {}
        assert rotation_kwargs(1024, 0) == {"max_bytes": 1024}
        assert rotation_kwargs(0, 2) == {"backup_count": 2}

    def test_omits_negative_values(self) -> None:
        """maxBytes=-1 would roll over on every record, so a negative is dropped too."""
        from sova.utils.logging import rotation_kwargs

        assert rotation_kwargs(-1, -1) == {}
        assert rotation_kwargs(-1, 2) == {"backup_count": 2}
        assert rotation_kwargs(1024, -1) == {"max_bytes": 1024}

    def test_server_config_defaults_forward_documented_values(self) -> None:
        """The values every writer gets when a project never configures rotation."""
        from sova.config.models import ProjectConfig
        from sova.utils.logging import rotation_kwargs

        cfg = ProjectConfig()
        assert rotation_kwargs(cfg.server.log_max_bytes, cfg.server.log_backup_count) == {
            "max_bytes": 10_485_760,
            "backup_count": 5,
        }


class TestOnlyTheServerRotates:
    """`sova run` shares .claude/sova.log with the server, and only the server rolls it over (issue #1675)."""

    def test_an_appending_writer_follows_a_rotation_it_did_not_make(self, log_dir: Path) -> None:
        from sova.utils.logging import get_logger, setup_logging

        log_file = log_dir / "sova.log"
        setup_logging(log_file=log_file, rotate=False, max_bytes=1)
        handlers = [h for h in logging.getLogger().handlers if getattr(h, "baseFilename", None) == str(log_file)]
        assert not any(isinstance(h, logging.handlers.RotatingFileHandler) for h in handlers)

        get_logger(component="test").info("before.rotation")
        log_file.rename(log_dir / "sova.log.1")  # the server's rollover
        get_logger(component="test").info("after.rotation")

        assert "before.rotation" in (log_dir / "sova.log.1").read_text(encoding="utf-8")
        assert "after.rotation" in log_file.read_text(encoding="utf-8")

    async def test_run_workflow_appends_without_rotating(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock, MagicMock, patch

        from sova.cli.commands.run import _run_workflow
        from sova.config.models import ProjectConfig
        from sova.roles.base import RoleResult

        cfg = ProjectConfig(server={"log_max_bytes": 4096, "log_backup_count": 9})
        role = MagicMock()
        role.name = "researcher"

        with (
            patch("sova.cli.commands.run.load_config", return_value=cfg),
            patch("sova.runs.validation.load_config", return_value=cfg),
            patch("sova.adapters.create_adapter", return_value=MagicMock()),
            patch("sova.db.session.init_db", new=AsyncMock()),
            patch("sova.utils.logging.setup_logging") as mock_setup,
            patch(
                "sova.roles.dispatcher.dispatch",
                new=AsyncMock(return_value=(role, RoleResult(success=True, summary="done"))),
            ),
            patch("sova.cli.commands.run._install_sigterm_handler"),
        ):
            await _run_workflow("1", project_dir=tmp_path, role_name="researcher", force=False)

        assert mock_setup.call_args.kwargs["rotate"] is False
        # The configured limits reach the run too: it rolls the file over when no server owns it.
        assert (mock_setup.call_args.kwargs["max_bytes"], mock_setup.call_args.kwargs["backup_count"]) == (4096, 9)


def _hold_lock(log_file: Path) -> IO[str]:
    """Take the rotation lock through a file of its own, as another process would (flock is per open file)."""
    fd = open(log_file.with_name(log_file.name + ".rotate.lock"), "a", encoding="utf-8")
    try:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        fd.close()
        raise
    return fd


def _file_handler(log_file: Path) -> logging.FileHandler:
    (handler,) = [h for h in logging.getLogger().handlers if getattr(h, "baseFilename", None) == str(log_file)]
    assert isinstance(handler, logging.FileHandler)
    return handler


def _emit(handler: logging.Handler, count: int, text: str = "x" * 60) -> None:
    for _ in range(count):
        handler.handle(logging.LogRecord("sova", logging.INFO, "", 0, text, None, None))


class TestRotationIsOptIn:
    """Only the server claims rotation; a caller that forgets the flag appends (issue #1675)."""

    def test_the_default_writer_does_not_rotate(self, log_dir: Path) -> None:
        from sova.utils.logging import setup_logging

        log_file = log_dir / "sova.log"
        setup_logging(log_file=log_file)

        assert not isinstance(_file_handler(log_file), logging.handlers.RotatingFileHandler)

    def test_only_the_server_call_site_requests_rotation(self) -> None:
        """Every setup_logging() call under sova/ passes a literal rotate, and only the server's passes True."""
        rotating: set[str] = set()
        for path in sorted((REPO_ROOT / "sova").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name != "setup_logging":
                    continue
                relative = path.relative_to(REPO_ROOT).as_posix()
                for keyword in node.keywords:
                    if keyword.arg is None:
                        # Only rotation_kwargs() may be unpacked: it yields max_bytes and backup_count, never rotate.
                        value = keyword.value
                        unpacks_limits = isinstance(value, ast.Call) and getattr(value.func, "id", None) == (
                            "rotation_kwargs"
                        )
                        assert unpacks_limits, f"{relative}: setup_logging(**...) hides its rotate value"
                        continue
                    if keyword.arg == "rotate":
                        assert isinstance(keyword.value, ast.Constant), f"{relative}: rotate must be a literal"
                        if keyword.value.value is True:
                            rotating.add(relative)

        assert rotating == {"sova/dashboard/app.py"}


@needs_flock
class TestOneRotationOwner:
    """With no server for the project, a `sova run` still bounds its log, one process at a time (issue #1675)."""

    def test_an_unowned_oversized_log_is_rolled_over_once_at_start(self, log_dir: Path) -> None:
        from sova.utils.logging import setup_logging

        log_file = log_dir / "sova.log"
        log_file.write_text("x" * 200, encoding="utf-8")
        (log_dir / "sova.log.1").write_text("older", encoding="utf-8")

        setup_logging(log_file=log_file, rotate=False, max_bytes=100, backup_count=2)

        assert (log_dir / "sova.log.1").read_text(encoding="utf-8") == "x" * 200
        assert (log_dir / "sova.log.2").read_text(encoding="utf-8") == "older"
        assert log_file.stat().st_size < 200

    def test_a_small_log_is_left_alone(self, log_dir: Path) -> None:
        from sova.utils.logging import setup_logging

        log_file = log_dir / "sova.log"
        log_file.write_text("x" * 50, encoding="utf-8")

        setup_logging(log_file=log_file, rotate=False, max_bytes=100, backup_count=2)

        assert not (log_dir / "sova.log.1").exists()

    @pytest.mark.parametrize(("max_bytes", "backup_count"), [(0, 2), (100, 0), (-1, 2)])
    def test_a_non_positive_limit_never_rolls_over(self, log_dir: Path, max_bytes: int, backup_count: int) -> None:
        """As in RotatingFileHandler, maxBytes or backupCount of 0 means never roll over."""
        from sova.utils.logging import _rotate_unowned_log

        log_file = log_dir / "sova.log"
        log_file.write_text("x" * 200, encoding="utf-8")

        assert _rotate_unowned_log(log_file, max_bytes, backup_count) is None

        assert not (log_dir / "sova.log.1").exists()
        assert log_file.read_text(encoding="utf-8") == "x" * 200

    def test_a_log_whose_rotation_is_owned_elsewhere_is_never_rolled_over(self, log_dir: Path) -> None:
        from sova.utils.logging import setup_logging

        log_file = log_dir / "sova.log"
        log_file.write_text("x" * 200, encoding="utf-8")
        owner = _hold_lock(log_file)
        try:
            setup_logging(log_file=log_file, rotate=False, max_bytes=100, backup_count=2)
        finally:
            owner.close()

        assert not (log_dir / "sova.log.1").exists()
        assert log_file.read_text(encoding="utf-8").startswith("x" * 200)

    def test_the_rotating_server_holds_the_lock_for_its_lifetime(self, log_dir: Path) -> None:
        from sova.utils.logging import setup_logging

        log_file = log_dir / "sova.log"
        setup_logging(log_file=log_file, rotate=True, max_bytes=1024, backup_count=3)

        with pytest.raises(BlockingIOError):
            _hold_lock(log_file)


@needs_flock
class TestServerTakesOverAHeldLock:
    """A server that starts while another process holds the lock never rotates until it holds it itself."""

    def test_rotation_waits_for_the_lock_then_the_server_takes_over(
        self, log_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.utils import logging as logging_mod

        monkeypatch.setattr(logging_mod, "_OWNER_RETRY_S", 0.0)
        log_file = log_dir / "sova.log"
        renames_by_holder: list[bool] = []
        original_rotate = logging.handlers.RotatingFileHandler.rotate

        def spy_rotate(self: logging.handlers.RotatingFileHandler, source: str, dest: str) -> None:
            renames_by_holder.append(Path(self.baseFilename).resolve() in logging_mod._rotation_locks)
            original_rotate(self, source, dest)

        monkeypatch.setattr(logging.handlers.RotatingFileHandler, "rotate", spy_rotate)

        def no_sleep(_seconds: float) -> None:
            raise AssertionError("setup_logging() must not wait for the lock")

        monkeypatch.setattr(time, "sleep", no_sleep)

        previous_holder = _hold_lock(log_file)
        try:
            logging_mod.setup_logging(log_file=log_file, rotate=True, max_bytes=200, backup_count=2)
            handler = _file_handler(log_file)
            _emit(handler, 20)

            assert not (log_dir / "sova.log.1").exists()
            assert renames_by_holder == []
            assert log_file.stat().st_size > 200
        finally:
            previous_holder.close()

        _emit(handler, 20)

        assert (log_dir / "sova.log.1").exists()
        assert renames_by_holder
        assert all(renames_by_holder)
        with pytest.raises(BlockingIOError):
            _hold_lock(log_file)

    def test_a_waiting_server_follows_a_rollover_the_holder_made(
        self, log_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.utils import logging as logging_mod

        monkeypatch.setattr(logging_mod, "_OWNER_RETRY_S", 0.0)
        log_file = log_dir / "sova.log"
        holder = _hold_lock(log_file)
        try:
            logging_mod.setup_logging(log_file=log_file, rotate=True, max_bytes=10_000, backup_count=2)
            handler = _file_handler(log_file)
            _emit(handler, 1, "before.rotation")
            log_file.rename(log_dir / "sova.log.1")  # the holder's rollover (a run's start, or the old server)
            _emit(handler, 1, "after.rotation")
        finally:
            holder.close()

        assert "before.rotation" in (log_dir / "sova.log.1").read_text(encoding="utf-8")
        assert "after.rotation" in log_file.read_text(encoding="utf-8")
        assert "after.rotation" not in (log_dir / "sova.log.1").read_text(encoding="utf-8")


class TestLockFailures:
    """A lock that cannot work never looks like a held one, and never leaks its file."""

    @needs_flock
    def test_try_lock_closes_the_file_and_raises_on_a_non_contention_error(
        self, log_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.utils import logging as logging_mod

        opened: list[IO[str]] = []

        def recording_open(*args: object, **kwargs: object) -> IO[str]:
            fd = open(*args, **kwargs)  # noqa: SIM115 (closed by the code under test)
            opened.append(fd)
            return fd

        def failing_flock(_fd: int, _op: int) -> None:
            raise OSError(errno.ENOLCK, "no locks available")

        monkeypatch.setattr(logging_mod, "open", recording_open, raising=False)
        monkeypatch.setattr(logging_mod.fcntl, "flock", failing_flock)

        with pytest.raises(OSError) as raised:
            logging_mod._try_lock(log_dir / "sova.log.rotate.lock")

        assert raised.value.errno == errno.ENOLCK
        assert len(opened) == 1
        assert opened[0].closed

    @needs_flock
    def test_an_unusable_lock_leaves_the_server_the_single_owner_and_is_logged(
        self, log_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from sova.utils import logging as logging_mod

        def failing_flock(_fd: int, _op: int) -> None:
            raise OSError(errno.EOPNOTSUPP, "operation not supported")

        monkeypatch.setattr(logging_mod.fcntl, "flock", failing_flock)
        log_file = log_dir / "sova.log"
        logging_mod.setup_logging(log_file=log_file, rotate=True, max_bytes=200, backup_count=2)
        _emit(_file_handler(log_file), 20)

        assert "logging.rotation_lock_unavailable" in capsys.readouterr().err
        assert (log_dir / "sova.log.1").exists()

    def test_without_fcntl_only_the_server_rotates(self, log_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from sova.utils import logging as logging_mod

        monkeypatch.setattr(logging_mod, "fcntl", None)
        log_file = log_dir / "sova.log"
        log_file.write_text("x" * 300, encoding="utf-8")

        logging_mod.setup_logging(log_file=log_file, rotate=False, max_bytes=200, backup_count=2)
        assert not (log_dir / "sova.log.1").exists()

        logging.getLogger().removeHandler(handler := _file_handler(log_file))
        handler.close()
        logging_mod.setup_logging(log_file=log_file, rotate=True, max_bytes=200, backup_count=2)
        _emit(_file_handler(log_file), 1)
        assert (log_dir / "sova.log.1").exists()
