"""Structured logging setup for SOVA using structlog.

Importing this module installs a fallback configuration (stderr, WARNING and above,
plain tracebacks without frame locals; see ``_configure_fallback()``) unless structlog
is already configured. ``setup_logging()`` replaces it for ``sova run`` and the dashboard.

A server's terminal is the readable console (``sova.utils.log_console``); ``.claude/sova.log`` keeps every event as one
JSON object per line, library messages included.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

import structlog

try:
    import fcntl
except ImportError:  # non-POSIX (Windows): no flock, so the single-owner fallback applies (see setup_logging())
    fcntl = None  # type: ignore[assignment]

_NAME_TO_LEVEL: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

_log_file_handle: object | None = None
# The root handler of a server's readable console, kept so that the next setup removes it.
_readable_handler: logging.Handler | None = None

# Libraries that log every request, model call or plugin at INFO: only their warnings and errors are kept.
_CHATTY_LIBRARIES = (
    "LiteLLM",
    "LiteLLM Router",
    "LiteLLM Proxy",
    "alembic",
    "httpcore",
    "httpx",
    "uvicorn.access",
)

# What the running work belongs to (project, run_id). Not structlog's own contextvars: those would also reach the
# captured console output of a `sova run`, which the run page parses line by line.
_log_scope: ContextVar[Mapping[str, str | int] | None] = ContextVar("sova_log_scope", default=None)

# How long the same traceback is written only once to the log file; later records point back to the first.
_TRACEBACK_WINDOW_S = 3600.0
_MAX_TRACEBACKS = 200

# Beside the log (``sova.log.rotate.lock``): the server holds it for its lifetime, which makes it the file's one
# rotation owner; a non-rotating writer rolls the file over only while it can take the lock itself.
_ROTATION_LOCK_SUFFIX = ".rotate.lock"
# How often a rotation owner that could not take the lock yet (the previous server still holds it during a restart
# handover) retries, without waiting, on its next record.
_OWNER_RETRY_S = 1.0
# Every log file whose rotation lock this process holds, keyed by resolved path, and the open lock file holding it.
_rotation_locks: dict[Path, IO[str]] = {}


def project_scope(project_dir: Path) -> dict[str, str]:
    """The scope fields of a project: the name a line shows and the path that tells two of that name apart."""
    return {"project": project_dir.name, "project_path": str(project_dir)}


def bind_log_scope(**fields: str | int) -> None:
    """Add *fields* (``project``, ``run_id``) to every event this task, and each task it starts, logs from here on."""
    _log_scope.set({**(_log_scope.get() or {}), **fields})


@contextmanager
def log_scope(**fields: str | int) -> Iterator[None]:
    """``bind_log_scope()`` for the length of a ``with`` block."""
    token = _log_scope.set({**(_log_scope.get() or {}), **fields})
    try:
        yield
    finally:
        _log_scope.reset(token)


def _with_scope(event_dict: MutableMapping[str, Any]) -> dict[str, Any]:
    """A copy of *event_dict* with the running work's scope added; a field the event names itself wins."""
    return {**(_log_scope.get() or {}), **event_dict}


def _stderr_logger_factory(*_args: object) -> structlog.PrintLogger:
    """Build a PrintLogger bound to whatever ``sys.stderr`` is at call time.

    Resolved per call rather than captured once, so a process that swaps
    ``sys.stderr`` later (pytest capture, a redirected stream) still sees the
    record on the stream it is actually reading.
    """
    return structlog.PrintLogger(file=sys.stderr)


def _configure_fallback() -> None:
    """Install the default configuration used until ``setup_logging()`` replaces it.

    Only ``sova run`` and the dashboard call ``setup_logging()``, so every other CLI
    command (``sova install``, ``sova uninstall``, ``sova config get``) logs through
    this. It reproduces what ``logging.lastResort`` gave the stdlib loggers these
    modules used before the move to structlog, in three respects:

    - stderr, not structlog's default stdout: a warning raised while loading config
      (``sova config get``'s "Skipping setting ...") must not land on the stdout a
      script reads a value from.
    - WARNING and above, not structlog's default of every level: debug and info
      events are for a process that opted into a level through ``setup_logging()``.
    - a plain traceback, never frame locals: structlog's default ``ConsoleRenderer``
      renders ``exc_info`` through rich with ``show_locals=True``, which prints every
      local in every frame, so a failed ``settings.json`` write in
      ``inject_agent_permissions()`` would put the file's ``env`` tokens on stderr.
      ``lastResort`` never rendered locals; neither may this.

    ``cache_logger_on_first_use`` stays off so a logger created before
    ``setup_logging()`` runs still picks up the configuration it installs.
    """
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
            structlog.dev.ConsoleRenderer(
                colors=sys.stderr.isatty(),
                exception_formatter=structlog.dev.plain_traceback,
            ),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
        logger_factory=_stderr_logger_factory,
    )


# Importing this module configures structlog when nothing else has: the only
# import-time side effect, and it is skipped when a caller (a test, an embedding
# application) configured structlog first.
if not structlog.is_configured():
    _configure_fallback()


def rotation_kwargs(max_bytes: int, backup_count: int) -> dict[str, int]:
    """Build ``setup_logging()``'s rotation kwargs from configured values.

    ``ServerConfig`` already defaults these to ``10_485_760`` and ``5``, so a
    non-positive value only ever arrives as an explicit operator setting, and
    neither one can be honoured: ``RotatingFileHandler(maxBytes=0)`` never
    rolls over at all, and a negative ``maxBytes`` rolls over on every single
    record. Both are dropped so ``setup_logging()``'s own matching default
    applies, which keeps the file bounded (the point of configuring it).
    Overriding an explicit operator value is logged rather than done in
    silence, so "I set 0 and it still rotates" is answerable from the log.

    The server owns a project's ``.claude/sova.log`` rotation; every other
    writer opens it with ``rotate=False`` and uses these only to roll an
    oversized file over at its start when no server owns it (see
    ``setup_logging()``).
    """
    kwargs: dict[str, int] = {}
    if max_bytes > 0:
        kwargs["max_bytes"] = max_bytes
    else:
        get_logger(component="utils.logging").warning("logging.rotation_max_bytes_ignored", configured=max_bytes)
    if backup_count > 0:
        kwargs["backup_count"] = backup_count
    else:
        get_logger(component="utils.logging").warning("logging.rotation_backup_count_ignored", configured=backup_count)
    return kwargs


def _rotation_lock_path(log_file: Path) -> Path:
    return log_file.with_name(log_file.name + _ROTATION_LOCK_SUFFIX)


def _try_lock(lock_path: Path) -> IO[str] | None:
    """Open *lock_path* and take its exclusive lock without waiting; None when another process holds it.

    Any other ``flock`` failure (``ENOLCK``, ``EOPNOTSUPP`` on a filesystem without locks) closes the file and is
    raised: it means the lock cannot work here, not that someone else holds it.
    """
    fd = open(lock_path, "a", encoding="utf-8")
    try:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fd.close()
        return None
    except OSError:
        fd.close()
        raise
    return fd


def _claim_rotation(resolved_log: Path) -> bool:
    """Take *resolved_log*'s rotation lock for this process's lifetime, without waiting; False while another holds it.

    Raises ``OSError`` when the lock cannot be taken at all (see ``_try_lock()``).
    """
    if resolved_log in _rotation_locks:
        return True
    fd = _try_lock(_rotation_lock_path(resolved_log))
    if fd is None:
        return False
    _rotation_locks[resolved_log] = fd
    return True


def _release_rotation_locks() -> None:
    """Release every rotation lock this process holds (tests; a process exiting releases them anyway)."""
    while _rotation_locks:
        _, fd = _rotation_locks.popitem()
        fd.close()


class _OwnedRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """A ``RotatingFileHandler`` that rolls the file over only while this process holds its rotation lock.

    Until it holds the lock it appends like a ``WatchedFileHandler``, reopening the file once another process
    renamed it, and retries the lock without waiting at most every ``_OWNER_RETRY_S`` on a record. So the server
    takes over rotation as soon as the previous holder (the old server during a restart handover, or a ``sova run``
    rolling the file over at its start) releases it, and two processes never rotate one file.

    Without ``fcntl``, or when ``flock`` fails for a reason other than contention, there is no lock to hold, and
    this handler rotates as the single owner: only the server opens one, and every other writer then never rotates.
    """

    def __init__(self, filename: Path, *, max_bytes: int, backup_count: int) -> None:
        super().__init__(filename, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
        self._resolved = Path(self.baseFilename).resolve()
        self._locking = fcntl is not None
        self._next_claim_at = 0.0
        self.lock_error: OSError | None = None
        self._dev, self._ino = -1, -1
        self._stat_stream()
        self.owns_rotation()

    def owns_rotation(self) -> bool:
        """True while this handler may rotate: it holds the lock, or there is no usable lock (single owner)."""
        if not self._locking or self._resolved in _rotation_locks:
            return True
        now = time.monotonic()
        if now < self._next_claim_at:
            return False
        self._next_claim_at = now + _OWNER_RETRY_S
        try:
            return _claim_rotation(self._resolved)
        except OSError as exc:
            self.lock_error = exc
            self._locking = False
            return True

    def _stat_stream(self) -> None:
        if self.stream is None:
            return
        st = os.fstat(self.stream.fileno())
        self._dev, self._ino = st.st_dev, st.st_ino

    def _reopen_if_rotated(self) -> None:
        """Reopen the file when another process renamed it (``WatchedFileHandler``'s check)."""
        try:
            st = os.stat(self.baseFilename)
        except FileNotFoundError:
            st = None
        if st is not None and (st.st_dev, st.st_ino) == (self._dev, self._ino):
            return
        if self.stream is not None:
            self.stream.flush()
            self.stream.close()
            self.stream = None
        self.stream = self._open()
        self._stat_stream()

    def shouldRollover(self, record: logging.LogRecord) -> bool:  # noqa: N802 (stdlib override)
        owner = self.owns_rotation()
        self._reopen_if_rotated()
        return owner and bool(super().shouldRollover(record))

    def doRollover(self) -> None:  # noqa: N802 (stdlib override)
        super().doRollover()
        self._stat_stream()


def _roll_over(log_file: Path, backup_count: int) -> None:
    """Shift ``<log>.N`` up by one (dropping the oldest) and move *log_file* to ``<log>.1``, as RotatingFileHandler."""
    for index in range(backup_count - 1, 0, -1):
        source = log_file.with_name(f"{log_file.name}.{index}")
        if source.exists():
            os.replace(source, log_file.with_name(f"{log_file.name}.{index + 1}"))
    os.replace(log_file, log_file.with_name(f"{log_file.name}.1"))


def _rotate_unowned_log(log_file: Path, max_bytes: int, backup_count: int) -> OSError | None:
    """Roll *log_file* over once when it passed *max_bytes* and no process owns its rotation; the error, if any.

    For a non-rotating writer (``sova run``) of a project no server is running for: nothing else would ever bound
    the file. Only under the rotation lock, taken without waiting, so a running server (which holds it) stays the
    one rotation owner and two runs never rename the file under one another; the other writers' handlers reopen
    the new file on their next record. The size is read under the lock, so a run that lost a race finds it small.
    A non-positive limit never rolls over, as in ``RotatingFileHandler``, and without ``fcntl`` (no lock) a
    non-rotating writer never rotates: the server is then the single owner.
    """
    if max_bytes <= 0 or backup_count <= 0 or fcntl is None:
        return None
    # The resolved path, as the server's handler locks it: a symlinked project path must take the same lock file.
    log_file = log_file.resolve()
    if log_file in _rotation_locks:
        return None
    try:
        fd = _try_lock(_rotation_lock_path(log_file))
        if fd is None:
            return None
        try:
            if log_file.exists() and log_file.stat().st_size >= max_bytes:
                _roll_over(log_file, backup_count)
        finally:
            fd.close()
    except OSError as exc:
        return exc
    return None


@dataclass(frozen=True)
class ReadableOptions:
    """A server's terminal: *verbose* shows every event, *show_project* names the project on each line."""

    verbose: bool = False
    show_project: bool = False


def setup_logging(
    *,
    json_output: bool = False,
    level: str = "INFO",
    log_file: Path | None = None,
    max_bytes: int = 10_485_760,  # 10 MB
    backup_count: int = 5,
    rotate: bool = False,
    console: ReadableOptions | None = None,
) -> None:
    """Configure structlog for SOVA.

    Args:
        json_output: If True, output JSON lines (for dashboard streaming).
                     If False, output human-readable colored logs.
        level: Minimum log level (DEBUG, INFO, WARNING, ERROR).
        log_file: Optional path to a JSON-per-line log file (e.g. .claude/sova.log).
        max_bytes: Maximum size of log file before rotation (default 10 MB).
        backup_count: Number of rotated log files to keep (default 5).
        rotate: True only for the SOVA server, the rotation owner of ``.claude/sova.log`` (opt-in, guarded by a
            test). Several processes each rolling one shared file over rename it under one another and lose lines,
            so the server alone rotates it, and only while it holds ``<log>.rotate.lock``: it takes the lock
            without waiting, and while another process still holds it (the previous server during a restart,
            or a run rolling the file over) appends and retries on later records, taking over once it is free
            (``_OwnedRotatingFileHandler``). Every other writer (the default) appends and reopens the file when
            it was rotated (``WatchedFileHandler``), and rolls an oversized file over once at its start, by
            ``max_bytes`` and ``backup_count``, only while no process holds that lock (no server runs for the
            project). Without ``fcntl`` (non-POSIX) there is no lock: the server rotates as the single owner
            and the other writers never rotate.
        console: How a server's terminal reads (one plain sentence per thing that happened). None keeps structlog's
            own key=value line, which the run page parses in the captured output of a ``sova run``.
    """
    global _log_file_handle, _readable_handler

    if _readable_handler is not None:
        logging.getLogger().removeHandler(_readable_handler)
        _readable_handler = None

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    if json_output:
        renderer: structlog.types.Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    processors: list[structlog.types.Processor] = [
        *shared_processors,
        structlog.processors.format_exc_info,
    ]

    owner_pending = False
    lock_error: OSError | None = None
    rotation_error: OSError | None = None
    # One memory for both writers, so the log file holds each traceback once whoever logged it.
    tracebacks = _TracebackMemory()
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)

        rotating_handler: logging.FileHandler
        if rotate:
            owned = _OwnedRotatingFileHandler(log_file, max_bytes=max_bytes, backup_count=backup_count)
            lock_error = owned.lock_error
            owner_pending = lock_error is None and fcntl is not None and owned._resolved not in _rotation_locks
            rotating_handler = owned
        else:
            rotation_error = _rotate_unowned_log(log_file, max_bytes, backup_count)
            rotating_handler = logging.handlers.WatchedFileHandler(log_file, encoding="utf-8")
        rotating_handler.setLevel(_NAME_TO_LEVEL.get(level.upper(), logging.INFO))
        rotating_handler.setFormatter(_JsonLineFormatter(tracebacks))

        # Add the handler to Python's root logger so structlog can use it
        root_logger = logging.getLogger()
        root_logger.addHandler(rotating_handler)
        root_logger.setLevel(_NAME_TO_LEVEL.get(level.upper(), logging.INFO))

        _log_file_handle = rotating_handler
        processors.append(_FileLogProcessor(rotating_handler, tracebacks))
    else:
        _log_file_handle = None

    for library in _CHATTY_LIBRARIES:
        logging.getLogger(library).setLevel(logging.WARNING)
    if console is not None and not json_output:
        renderer = _install_readable_console(console)
    processors.append(renderer)

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(_NAME_TO_LEVEL.get(level.upper(), logging.INFO)),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )
    if owner_pending:
        # Normal during a restart handover: the handler takes over once the previous holder releases the lock.
        get_logger(component="utils.logging").info("logging.rotation_owner_pending", log_file=str(log_file))
    if lock_error is not None:
        get_logger(component="utils.logging").warning(
            "logging.rotation_lock_unavailable", log_file=str(log_file), error=str(lock_error)
        )
    if rotation_error is not None:
        get_logger(component="utils.logging").warning(
            "logging.unowned_rotation_failed", log_file=str(log_file), error=str(rotation_error)
        )


def _install_readable_console(options: ReadableOptions) -> structlog.types.Processor:
    """Point uvicorn's and every other library's records at the readable console, and return its processor."""
    from sova.utils.log_console import ReadableConsole, ReadableStdlibHandler

    global _readable_handler

    readable = ReadableConsole(verbose=options.verbose, show_project=options.show_project)
    root = logging.getLogger()
    _readable_handler = ReadableStdlibHandler(readable, _record_event)
    root.addHandler(_readable_handler)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    # uvicorn's own handlers print the same records a second time, in uvicorn's format.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        library_logger = logging.getLogger(name)
        library_logger.handlers.clear()
        library_logger.propagate = True

    def render(logger: object, method_name: str, event_dict: MutableMapping[str, Any]) -> str:
        return readable(logger, method_name, _with_scope(event_dict))

    return render


def _record_event(record: logging.LogRecord) -> dict[str, Any]:
    """A library's log record as an event of the same shape as SOVA's own."""
    event = _with_scope(
        {
            "component": record.name,
            "event": record.getMessage(),
            "level": record.levelname.lower(),
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat().replace("+00:00", "Z"),
        }
    )
    if record.exc_info and record.exc_info[0] is not None:
        event["exception"] = logging.Formatter().formatException(record.exc_info)
    if record.stack_info:
        event["stack"] = record.stack_info
    return event


class _JsonLineFormatter(logging.Formatter):
    """Writes a library's record as a JSON line too; ``_FileLogProcessor``'s records already are one."""

    def __init__(self, tracebacks: _TracebackMemory) -> None:
        super().__init__()
        self._tracebacks = tracebacks

    def format(self, record: logging.LogRecord) -> str:
        if getattr(record, "sova_json", False):
            return record.getMessage()
        # A rotating handler formats a record twice (to size it, then to write it); the second must not shorten it.
        line = getattr(record, "sova_line", None)
        if line is None:
            line = record.sova_line = json.dumps(self._tracebacks.shorten(_record_event(record)), default=str)
        return line


class _TracebackMemory:
    """Writes each distinct traceback once an hour: a failure repeated every minute once filled 80% of the log file."""

    def __init__(self) -> None:
        self._seen: OrderedDict[int, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()

    def shorten(self, event: dict[str, Any]) -> dict[str, Any]:
        """*event*, its traceback replaced by its last line and the time of the full one when that was just written."""
        trace = event.get("exception")
        if not isinstance(trace, str):
            return event
        from sova.utils.log_sentences import exception_line

        key, now = hash((event.get("event"), trace)), time.monotonic()
        with self._lock:
            seen = self._seen.get(key)
            if seen is not None and now - seen[0] < _TRACEBACK_WINDOW_S:
                return {**event, "exception": exception_line(trace), "traceback_logged_at": seen[1]}
            self._seen[key] = (now, str(event.get("timestamp", "")))
            self._seen.move_to_end(key)
            while len(self._seen) > _MAX_TRACEBACKS:
                self._seen.popitem(last=False)
            return event


class _FileLogProcessor:
    """Structlog processor that writes a JSON copy of each event to a file via handler.emit().

    Uses the handler's emit() method so RotatingFileHandler rotation logic
    (shouldRollover / doRollover) is triggered on each log line.
    """

    def __init__(self, handler: logging.Handler, tracebacks: _TracebackMemory) -> None:
        self._handler = handler
        self._json_serializer = structlog.processors.JSONRenderer()
        self._tracebacks = tracebacks

    def __call__(self, logger: object, method_name: str, event_dict: dict) -> dict:
        if self._handler:
            try:
                event = self._tracebacks.shorten(_with_scope(event_dict))
                json_line = self._json_serializer(logger, method_name, event)
                level = _NAME_TO_LEVEL.get(event_dict.get("level", "").upper(), logging.INFO)
                record = logging.LogRecord(
                    name="sova",
                    level=level,
                    pathname="",
                    lineno=0,
                    msg=json_line,
                    args=None,
                    exc_info=None,
                )
                record.sova_json = True
                self._handler.emit(record)
            except Exception:  # noqa: BLE001 (logging from inside a log processor would recurse; drop the record)
                pass
        return event_dict


def get_logger(**initial_values: str) -> structlog.stdlib.BoundLogger:
    """Get a structured logger with optional initial context values."""
    return structlog.get_logger(**initial_values)
