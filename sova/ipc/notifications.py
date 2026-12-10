"""Notification system for human-in-the-loop workflows.

Sends desktop, Slack, email, webhook and ntfy notifications for agent events.
Each carries a NotificationKind; ntfy alone filters by kind.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import shutil
import smtplib
import sys
import threading
import time
from collections.abc import Coroutine
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from enum import StrEnum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx

from sova.config.context import resolve_project_dir
from sova.config.models import NotificationConfig
from sova.llm.keyring_store import resolve_ntfy_token
from sova.utils.logging import get_logger
from sova.utils.shell import run

log = get_logger(component="ipc.notifications")

_background_tasks: set[asyncio.Task[None]] = set()

# Unknown ntfy_events entries already warned about, so one typo logs once per process, not on every notify().
_warned_unknown_events: set[str] = set()

_ICON_PATH = Path(__file__).parent.parent.parent / "assets" / "agent-icon.png"

_HTTP_TIMEOUT_SECONDS = 30

# An ntfy push is tried up to three times, sleeping these delays between attempts, each attempt bounded by its own
# shorter timeout, so the whole sequence (at most _NTFY_WORST_CASE_SECONDS) fits inside drain_notifications()'s
# default wait and a short-lived command exits with its push delivered or given up on.
_NTFY_RETRY_DELAYS_SECONDS = (1.0, 2.0)
_NTFY_ATTEMPTS = len(_NTFY_RETRY_DELAYS_SECONDS) + 1
_NTFY_ATTEMPT_TIMEOUT_SECONDS = 5.0
_NTFY_WORST_CASE_SECONDS = _NTFY_ATTEMPTS * _NTFY_ATTEMPT_TIMEOUT_SECONDS + sum(_NTFY_RETRY_DELAYS_SECONDS)
# What runs after the last attempt, in the same background task: the state-file write and the desktop banner. Each
# is cut off at its own bound (the write's thread may outlive it, the drain only stops waiting), so the drain below
# always has room for the worst-case sequence plus both. The flock inside the write gives up a little sooner than
# the write's bound, so a stuck lock frees its thread too.
_STATE_FILE_BUDGET_SECONDS = 1.0
_STATE_LOCK_TIMEOUT_SECONDS = 0.8
_STATE_LOCK_POLL_SECONDS = 0.02
_DESKTOP_FALLBACK_BUDGET_SECONDS = 5.0
_DRAIN_TIMEOUT_SECONDS = 25.0


class NotificationKind(StrEnum):
    """What a notification means to the person receiving it (drives the ntfy filter, priority and tags)."""

    NEEDS_HUMAN = "needs_human"
    FAILED = "failed"
    FINISHED = "finished"
    INFO = "info"


_KIND_VALUES = frozenset(NotificationKind)


class SendOutcome(StrEnum):
    """How one webhook-style POST ended; only ``RETRYABLE`` is worth another attempt."""

    SENT = "sent"
    RETRYABLE = "retryable"  # a network error, a timeout, 429 or a 5xx answer
    REJECTED = "rejected"  # any other non-2xx answer, or a request that cannot be built (bad URL or header)
    SKIPPED = "skipped"  # the channel is not configured, nothing was sent


@dataclass
class PushState:
    """One project's ntfy delivery record: when a push last got through and how many failed in a row since.

    Holds no URL, topic or token, so it can be shown anywhere.
    """

    last_success_at: datetime | None = None
    last_failure_at: datetime | None = None
    consecutive_failures: int = 0


# Every process that pushes for a project (the server, each agent's own `sova run`) records the final outcome in
# this file under the project's `.claude/agent-control/`, so the server's health payload and phone page see the
# agents' pushes too. A project without `.claude/` keeps its record in this process's memory instead.
PUSH_STATE_FILENAME = "ntfy-push.json"
_CONTROL_DIR = "agent-control"

# In-memory fallback, keyed by the resolved project directory; written from worker threads, hence the lock.
_push_states: dict[str, PushState] = {}
_push_states_lock = threading.Lock()


def reset_push_states() -> None:
    """Forget the in-memory push records (the file-backed ones belong to their projects)."""
    with _push_states_lock:
        _push_states.clear()


def _push_key(project_dir: Path | None) -> str:
    return str(resolve_project_dir(project_dir).resolve())


def _push_state_file(project_dir: Path | None) -> Path | None:
    """The project's shared push-state file, or None when the directory has no ``.claude/`` (not a SOVA project)."""
    state_dir = resolve_project_dir(project_dir).resolve() / ".claude"
    return state_dir / _CONTROL_DIR / PUSH_STATE_FILENAME if state_dir.is_dir() else None


def _parse_stamp(value: object) -> datetime | None:
    """An aware UTC datetime from a stored ISO string; a naive one is read as UTC so it compares with the rest."""
    if not value:
        return None
    stamp = datetime.fromisoformat(str(value))
    return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=timezone.utc)


def _flock_bounded(fd: int, operation: int) -> None:
    """``flock`` with a bounded wait: poll without blocking, raising ``TimeoutError`` (an ``OSError``) at the limit."""
    deadline = time.monotonic() + _STATE_LOCK_TIMEOUT_SECONDS
    while True:
        try:
            fcntl.flock(fd, operation | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise TimeoutError("push state file lock is held") from None
            time.sleep(_STATE_LOCK_POLL_SECONDS)


def _parse_push_state(raw: bytes) -> PushState:
    """A PushState from the file's JSON; an empty, non-UTF-8 or damaged file starts the record over.

    Takes bytes and decodes them here, so a file that is not text fails the same way damaged JSON does, for the
    writer as well as the reader.
    """
    try:
        text = raw.decode("utf-8")
        data = json.loads(text) if text.strip() else {}
        return PushState(
            last_success_at=_parse_stamp(data.get("last_success_at")),
            last_failure_at=_parse_stamp(data.get("last_failure_at")),
            consecutive_failures=int(data.get("consecutive_failures", 0)),
        )
    except (ValueError, TypeError, AttributeError, OverflowError):
        log.warning("notify.push_state_damaged")
        return PushState()


def _apply_push_result(state: PushState, delivered: bool) -> None:
    now = datetime.now(timezone.utc)
    if delivered:
        state.last_success_at = now
        state.consecutive_failures = 0
    else:
        state.last_failure_at = now
        state.consecutive_failures += 1


def _record_in_file(path: Path, delivered: bool) -> int:
    """Read, update and rewrite the shared file under an exclusive flock, so two processes never lose a count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    with os.fdopen(fd, "r+b") as handle:
        _flock_bounded(handle.fileno(), fcntl.LOCK_EX)  # released when the file closes
        state = _parse_push_state(handle.read())
        _apply_push_result(state, delivered)
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(_push_state_dict(state)).encode("utf-8"))
        handle.flush()
    return state.consecutive_failures


def record_push_result(project_dir: Path | None, delivered: bool) -> int:
    """Record the final outcome of one ntfy push (after its retries); returns the consecutive-failure count.

    Blocking file I/O: an event loop calls it through ``asyncio.to_thread``. A file that cannot be written is
    logged and the outcome kept in this process's memory instead, so the caller still gets a count.
    """
    path = _push_state_file(project_dir)
    if path is not None:
        try:
            return _record_in_file(path, delivered)
        except OSError:
            log.warning("notify.push_state_unwritable", path=str(path), exc_info=True)
    with _push_states_lock:
        state = _push_states.setdefault(_push_key(project_dir), PushState())
        _apply_push_result(state, delivered)
        return state.consecutive_failures


def _latest(state: PushState) -> datetime | None:
    stamps = [stamp for stamp in (state.last_success_at, state.last_failure_at) if stamp is not None]
    return max(stamps) if stamps else None


def _newer_of(first: datetime | None, second: datetime | None) -> datetime | None:
    stamps = [stamp for stamp in (first, second) if stamp is not None]
    return max(stamps) if stamps else None


def _merge_push_states(from_file: PushState, in_memory: PushState) -> PushState:
    """The file's record with this process's in-memory one folded in, for a file that could not be written.

    ``record_push_result`` keeps an outcome in memory when the file is unwritable, so the file alone would show a
    stale picture of exactly the outage that most needs to be visible. Each timestamp takes its later value, and
    the failure count belongs to whichever record saw the latest event.
    """
    memory_at, file_at = _latest(in_memory), _latest(from_file)
    if memory_at is None:
        return from_file
    newest = in_memory if file_at is None or memory_at > file_at else from_file
    return PushState(
        last_success_at=_newer_of(from_file.last_success_at, in_memory.last_success_at),
        last_failure_at=_newer_of(from_file.last_failure_at, in_memory.last_failure_at),
        consecutive_failures=newest.consecutive_failures,
    )


def _read_push_state(project_dir: Path) -> PushState:
    with _push_states_lock:
        remembered = _push_states.get(_push_key(project_dir), PushState())
        in_memory = PushState(
            last_success_at=remembered.last_success_at,
            last_failure_at=remembered.last_failure_at,
            consecutive_failures=remembered.consecutive_failures,
        )
    path = _push_state_file(project_dir)
    if path is not None:
        try:
            with path.open("rb") as handle:
                _flock_bounded(handle.fileno(), fcntl.LOCK_SH)
                return _merge_push_states(_parse_push_state(handle.read()), in_memory)
        except FileNotFoundError:
            pass
        except OSError:
            log.warning("notify.push_state_unreadable", path=str(path), exc_info=True)
    return in_memory


def _push_state_dict(state: PushState) -> dict[str, Any]:
    return {
        "last_success_at": state.last_success_at.isoformat() if state.last_success_at else None,
        "last_failure_at": state.last_failure_at.isoformat() if state.last_failure_at else None,
        "consecutive_failures": state.consecutive_failures,
    }


def push_status(project_dir: Path, config: NotificationConfig | None) -> dict[str, Any]:
    """The project's push delivery state for ``/api/health`` and the phone page: counters and timestamps only.

    Covers every process's pushes (the shared state file). ``configured`` is False when ntfy has no URL or topic,
    and None when the caller could not load the project's config (*config* None).
    Never graded: a phone-alert outage is reported, and is no reason for a service manager to restart the server.
    Blocking file I/O: an event loop calls it through ``asyncio.to_thread``.
    """
    return {
        "configured": bool(config.ntfy_url.strip() and config.ntfy_topic.strip()) if config is not None else None,
        **_push_state_dict(_read_push_state(project_dir)),
    }


# ntfy JSON priority is an integer: 3 is the default, 4 is high.
_NTFY_PRIORITY: dict[NotificationKind, int] = {NotificationKind.NEEDS_HUMAN: 4}
_NTFY_DEFAULT_PRIORITY = 3

# ntfy rejects or attaches a message body over 4096 bytes; a step error can be far longer.
_NTFY_MAX_MESSAGE_BYTES = 4096

# ntfy short-code tags (plain text, rendered by ntfy clients).
_NTFY_TAGS: dict[NotificationKind, list[str]] = {
    NotificationKind.NEEDS_HUMAN: ["bell"],
    NotificationKind.FAILED: ["warning"],
    NotificationKind.FINISHED: ["white_check_mark"],
    NotificationKind.INFO: ["information_source"],
}


def _coerce_kind(kind: str) -> NotificationKind:
    """Normalize a plain string to a NotificationKind; an unknown value becomes INFO, never an error."""
    try:
        return NotificationKind(str(kind).strip().lower())
    except ValueError:
        log.warning("notify.unknown_kind", kind=str(kind))
        return NotificationKind.INFO


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """Cut *text* to at most *max_bytes* UTF-8 bytes without splitting a character."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


# Dashboard pages (sova/dashboard/app.py): `/work/{run_id}` is the run detail page; the older `/runs/{id}`
# only redirects to it. tests/test_ntfy_notifications.py pins both against the app's routes.
RUN_PAGE_PATH = "/work/{run_id}"
WORK_PAGE_PATH = "/work"


def build_item_url(link_base_url: str, run_id: int | None) -> str:
    """Link to the run page when the run is known, else to the Work page; "" without a base URL."""
    base = link_base_url.strip().rstrip("/")
    if not base:
        return ""
    path = RUN_PAGE_PATH.format(run_id=run_id) if run_id is not None else WORK_PAGE_PATH
    return f"{base}{path}"


def _ntfy_wants(config: NotificationConfig, kind: NotificationKind) -> bool:
    """Whether ntfy is configured and *kind* is one of ``ntfy_events`` (unknown entries are ignored)."""
    if not (config.ntfy_url.strip() and config.ntfy_topic.strip()):
        return False
    unknown = [
        event for event in config.ntfy_events if event not in _KIND_VALUES and event not in _warned_unknown_events
    ]
    if unknown:
        _warned_unknown_events.update(unknown)
        log.warning("notify.ntfy_unknown_events", events=unknown)
    return kind.value in config.ntfy_events


async def _safe_notify(log_event: str, coro: Coroutine[Any, Any, object], title: str) -> None:
    """Generic notification wrapper that logs but never raises."""
    try:
        await coro
    except Exception:  # noqa: BLE001 (notification delivery must never break the caller)
        log.warning(log_event, title=title, exc_info=True)


def _fire_and_forget(coro: Coroutine[Any, Any, object]) -> None:
    """Schedule a coroutine as a background task, preventing GC."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def drain_notifications() -> bool:
    """Wait for the queued sends of ``notify()`` to finish, so a process about to exit does not cancel them.

    ``notify()`` only schedules its senders; ``asyncio.run()`` cancels whatever is still pending when it returns.
    The wait is bounded by ``_DRAIN_TIMEOUT_SECONDS``, which covers an ntfy push's whole retry sequence
    (``_NTFY_WORST_CASE_SECONDS``); ``asyncio.wait`` never cancels the sends themselves when that bound fires.
    True when every queued send completed (or none was queued), False when the bound cut the wait short.
    """
    pending = {task for task in _background_tasks if not task.done()}
    if not pending:
        return True
    try:
        async with asyncio.timeout(_DRAIN_TIMEOUT_SECONDS):
            await asyncio.wait(pending)
    except TimeoutError:
        return False
    return True


def notify(
    config: NotificationConfig,
    title: str,
    message: str,
    *,
    kind: str = NotificationKind.INFO,
    subtitle: str = "",
    group: str = "",
    issue: str | int | None = None,
    pr_number: int | None = None,
    run_id: int | None = None,
    project_dir: Path | None = None,
) -> bool:
    """Send notifications as fire-and-forget background tasks; True when at least one channel was scheduled.

    This is the main entry point. It dispatches to desktop, Slack, email, webhook and ntfy
    based on the config via asyncio.create_task(). The caller does not
    await the notification delivery. Errors are logged but never raised.

    Every call site names its ``kind`` (a guard test enforces it); ``issue``, ``pr_number`` and
    ``run_id`` identify the item for the webhook payload and the ntfy click link. Only ntfy
    filters by kind (``notification.ntfy_events``): the other channels receive every event.
    ``project_dir`` scopes the ntfy token's keyring lookup (defaults to the active project). False means no
    channel is enabled for this event: nobody was told.
    """
    notification_kind = _coerce_kind(kind)
    url = build_item_url(config.link_base_url, run_id)
    scheduled = False

    if config.desktop:
        coro = send_desktop_notification(title, message, subtitle=subtitle, group=group)
        scheduled = True
        _fire_and_forget(_safe_notify("notify.desktop_failed", coro, title))

    if config.slack_webhook_url:
        slack_text = f"{subtitle}: {message}" if subtitle else message
        coro = send_slack_notification(config.slack_webhook_url, title, slack_text)
        scheduled = True
        _fire_and_forget(_safe_notify("notify.slack_failed", coro, title))

    if config.email_enabled and config.email_to and config.email_from and config.email_smtp_host:
        email_text = f"{subtitle}: {message}" if subtitle else message
        coro = send_email_notification(config, title, email_text)
        scheduled = True
        _fire_and_forget(_safe_notify("notify.email_failed", coro, title))

    if config.webhook_url:
        webhook_text = f"{subtitle}: {message}" if subtitle else message
        item = {
            "kind": notification_kind.value,
            "issue": str(issue) if issue not in (None, "") else None,
            "pr_number": pr_number,
            "run_id": run_id,
            "url": url or None,
        }
        coro = send_webhook_notification(config.webhook_url, config.webhook_headers, title, webhook_text, item=item)
        scheduled = True
        _fire_and_forget(_safe_notify("notify.webhook_failed", coro, title))

    if _ntfy_wants(config, notification_kind):
        # The title is the bold line on a lock screen, so it carries the event ("Developer failed #12") and the
        # body the detail; a constant "SOVA" title would make every push look alike until opened.
        ntfy_title = subtitle if subtitle else title
        coro = _deliver_ntfy(
            config, ntfy_title, message, kind=notification_kind, click_url=url, project_dir=project_dir
        )
        scheduled = True
        _fire_and_forget(_safe_notify("notify.ntfy_failed", coro, title))
    return scheduled


async def _deliver_ntfy(
    config: NotificationConfig,
    title: str,
    message: str,
    *,
    kind: NotificationKind,
    click_url: str,
    project_dir: Path | None,
) -> bool:
    """Send one ntfy push with retries, record its final outcome, and fall back to the desktop channel on failure.

    A network error, a timeout, 429 or a 5xx answer is tried again after a short backoff; any other answer (a bad
    token, a wrong topic) is final at once. Only the final outcome moves the project's push state.

    The fallback uses the existing desktop channel, and only where it is configured (``notification.desktop``).
    ``notify()`` has already put the event itself on the desktop then, so the fallback does not repeat it: it
    sends one banner when a run of failures starts, saying the phone is not getting alerts. The count is the
    project's shared one, so a run of failures spanning several agent processes still shows a single banner.
    True when the push got through.
    """
    outcome = SendOutcome.SKIPPED
    attempt = 0
    for attempt in range(1, _NTFY_ATTEMPTS + 1):
        outcome = await send_ntfy_notification(
            config, title, message, kind=kind, click_url=click_url, project_dir=project_dir
        )
        if outcome is not SendOutcome.RETRYABLE or attempt == _NTFY_ATTEMPTS:
            break
        delay = _NTFY_RETRY_DELAYS_SECONDS[attempt - 1]
        log.info("notify.ntfy_retry", attempt=attempt, delay_s=delay)
        await asyncio.sleep(delay)
    if outcome is SendOutcome.SKIPPED:
        return False
    delivered = outcome is SendOutcome.SENT
    try:
        async with asyncio.timeout(_STATE_FILE_BUDGET_SECONDS):
            failures = await asyncio.to_thread(record_push_result, project_dir, delivered)
    except TimeoutError:
        # The write's thread may still land the outcome; this task stops waiting so the drain keeps its budget.
        log.warning("notify.push_state_timeout", budget_s=_STATE_FILE_BUDGET_SECONDS)
        failures = 0
    if delivered:
        return True
    log.warning("notify.ntfy_undelivered", outcome=outcome.value, attempts=attempt, consecutive_failures=failures)
    if config.desktop and failures == 1:
        try:
            async with asyncio.timeout(_DESKTOP_FALLBACK_BUDGET_SECONDS):
                await send_desktop_notification(
                    "SOVA", f"Not delivered to your phone: {title}", subtitle="Phone alerts are failing"
                )
            log.info("notify.ntfy_desktop_fallback")
        except TimeoutError:
            log.warning("notify.ntfy_desktop_fallback_timeout", budget_s=_DESKTOP_FALLBACK_BUDGET_SECONDS)
    return False


async def send_desktop_notification(
    title: str,
    message: str,
    *,
    subtitle: str = "",
    group: str = "",
) -> None:
    """Send a desktop notification using platform-native tools."""
    if sys.platform == "darwin":
        if shutil.which("terminal-notifier"):
            await _notify_terminal_notifier(title, message, subtitle=subtitle, group=group)
        else:
            await _notify_jxa(title, message, subtitle=subtitle)
        log.info("notify.desktop", platform="macos", title=title)
    elif sys.platform == "linux":
        body = f"{subtitle}\n{message}" if subtitle else message
        await run("notify-send", title, body)
        log.info("notify.desktop", platform="linux", title=title)
    else:
        log.debug("notify.desktop.unsupported", platform=sys.platform)


async def _notify_terminal_notifier(
    title: str,
    message: str,
    *,
    subtitle: str = "",
    group: str = "",
) -> None:
    args = [
        "terminal-notifier",
        "-title",
        title,
        "-message",
        message,
        "-sound",
        "default",
    ]
    if subtitle:
        args += ["-subtitle", subtitle]
    if _ICON_PATH.exists():
        args += ["-appIcon", str(_ICON_PATH)]
    if group:
        args += ["-group", group]
    await run(*args)


async def _notify_jxa(title: str, message: str, *, subtitle: str = "") -> None:
    full_message = f"{subtitle}: {message}" if subtitle else message
    script = (
        "var app = Application.currentApplication();"
        "app.includeStandardAdditions = true;"
        f"app.displayNotification({json.dumps(full_message)},"
        f' {{withTitle: {json.dumps(title)}, soundName: "Glass"}});'
    )
    await run("osascript", "-l", "JavaScript", "-e", script)


def _url_host(url: str) -> str:
    """The hostname of a webhook URL, the only part of it safe to log: its path and query carry the secret."""
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


# Set while _post_hook() sends: httpx logs every request's full URL at INFO, and a webhook URL's path and
# query carry its secret, so its log record is reduced to the host while this is set.
_hook_request_in_flight: ContextVar[bool] = ContextVar("_hook_request_in_flight", default=False)


class _HookUrlLogFilter(logging.Filter):
    """Rewrite the URL in httpx's request log record to its hostname for a webhook POST."""

    def filter(self, record: logging.LogRecord) -> bool:
        if _hook_request_in_flight.get() and isinstance(record.args, tuple):
            record.args = tuple(_url_host(str(arg)) if isinstance(arg, httpx.URL) else arg for arg in record.args)
        return True


logging.getLogger("httpx").addFilter(_HookUrlLogFilter())  # stdlib-logging: filters httpx's own logger


def _is_retryable(exc: Exception) -> bool:
    """A network error, a timeout, 429 or a 5xx answer may pass on a later attempt; anything else will not."""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status == 429 or status >= 500
    if isinstance(exc, TimeoutError):
        return True
    return isinstance(exc, httpx.TransportError) and not isinstance(exc, httpx.UnsupportedProtocol)


async def _post_hook_outcome(
    failure_event: str,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    request_timeout: float = _HTTP_TIMEOUT_SECONDS,
    **log_fields: str,
) -> SendOutcome:
    """POST `payload` to a webhook; SENT on a 2xx answer, RETRYABLE or REJECTED (logged by host only) otherwise.

    The exception is not logged: httpx puts the full URL, secret included, in its message, and a
    traceback's frames hold the headers (the credential). httpx's own request log line is reduced to
    the host by `_HookUrlLogFilter`. `log_fields` adds safe context to the failure event.

    `request_timeout` bounds the whole request end to end: httpx's own timeout applies per phase (connect, write,
    each read), so a server trickling its answer could otherwise hold one attempt far longer.
    """
    in_flight = _hook_request_in_flight.set(True)
    try:
        async with asyncio.timeout(request_timeout), httpx.AsyncClient() as client:
            response = await client.post(url, json=payload, headers=headers, timeout=request_timeout)
            response.raise_for_status()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError, TimeoutError) as exc:
        # InvalidURL (a malformed URL, e.g. a bad port) is not an HTTPError, and its message quotes the URL.
        # ValueError covers a header value httpx cannot encode (UnicodeEncodeError, e.g. a non-ASCII
        # value `os.path.expandvars` produced), which would otherwise escape the outcome contract.
        status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
        log.warning(failure_event, host=_url_host(url), status=status, error=type(exc).__name__, **log_fields)
        return SendOutcome.RETRYABLE if _is_retryable(exc) else SendOutcome.REJECTED
    finally:
        _hook_request_in_flight.reset(in_flight)
    return SendOutcome.SENT


async def _post_hook(
    failure_event: str, url: str, payload: dict[str, Any], headers: dict[str, str], **log_fields: str
) -> bool:
    """POST `payload` to a webhook; True on a 2xx answer, False (logged by host only) on any send failure."""
    return await _post_hook_outcome(failure_event, url, payload, headers, **log_fields) is SendOutcome.SENT


async def send_slack_notification(webhook_url: str, title: str, message: str) -> bool:
    """Send a Slack notification via incoming webhook; True only when Slack accepted it.

    False when no URL is configured or delivery failed (logged by host only), so a caller that
    reports delivery (a "send test notification" action) can tell the user.
    """
    if not webhook_url:
        return False

    payload = {"text": f"*{title}*\n{message}"}
    if not await _post_hook("notify.slack_failed", webhook_url, payload, {}):
        return False
    log.info("notify.slack", title=title)
    return True


async def send_email_notification(config: NotificationConfig, title: str, message: str) -> None:
    """Send an email notification via SMTP."""
    if not config.email_enabled or not config.email_to or not config.email_from or not config.email_smtp_host:
        return

    def _send_email() -> None:
        msg = EmailMessage()
        msg["Subject"] = title
        msg["From"] = config.email_from
        msg["To"] = config.email_to
        msg.set_content(message)

        with smtplib.SMTP(config.email_smtp_host, config.email_smtp_port, timeout=30) as smtp:
            if config.email_smtp_starttls:
                smtp.starttls()
            if config.email_smtp_user and config.email_smtp_password:
                smtp.login(config.email_smtp_user, config.email_smtp_password)
            smtp.send_message(msg)

    await asyncio.to_thread(_send_email)
    log.info("notify.email", title=title, to=config.email_to)


async def send_webhook_notification(
    url: str, headers: str, title: str, message: str, *, item: dict[str, Any] | None = None
) -> bool:
    """Send a webhook notification via HTTP POST; True only when the endpoint answered 2xx.

    *item* adds fields (kind, issue, pr_number, run_id, url) next to ``title`` and ``message``, so
    consumers that only read those two keep working. False when no URL is configured or delivery
    failed (logged by host only).
    """
    if not url:
        return False

    parsed_headers: dict[str, str] = {}
    if headers:
        try:
            raw_headers = json.loads(headers)
            parsed_headers = {k: os.path.expandvars(v) for k, v in raw_headers.items()}
        except (json.JSONDecodeError, TypeError, AttributeError):
            # The headers are not logged: they usually carry the webhook's credential.
            log.warning("notify.webhook_headers_invalid")

    payload = {"title": title, "message": message, **(item or {})}
    if not await _post_hook("notify.webhook_failed", url, payload, parsed_headers):
        return False
    log.info("notify.webhook", title=title, host=_url_host(url))
    return True


async def send_ntfy_notification(
    config: NotificationConfig,
    title: str,
    message: str,
    *,
    kind: NotificationKind = NotificationKind.INFO,
    click_url: str = "",
    project_dir: Path | None = None,
) -> SendOutcome:
    """Publish one JSON message to a self-hosted ntfy server, in one attempt (``_deliver_ntfy()`` retries).

    SKIPPED when the URL or topic is empty. The bearer token is resolved here (keyring first),
    sent only in the Authorization header, and never logged; a missing token sends no header.
    A network error or non-2xx response is logged (host, status and error type only, like a webhook,
    since `ntfy_url` may carry userinfo) and returned as RETRYABLE or REJECTED, never raised.
    """
    base_url = config.ntfy_url.strip()
    topic = config.ntfy_topic.strip()
    if not base_url or not topic:
        return SendOutcome.SKIPPED

    payload: dict[str, Any] = {
        "topic": topic,
        "title": title,
        "message": _truncate_utf8(message, _NTFY_MAX_MESSAGE_BYTES),
        "priority": _NTFY_PRIORITY.get(kind, _NTFY_DEFAULT_PRIORITY),
        "tags": _NTFY_TAGS[kind],
    }
    if click_url:
        payload["click"] = click_url

    token = await asyncio.to_thread(resolve_ntfy_token, config.ntfy_token, resolve_project_dir(project_dir))
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    # JSON publishing posts to the server root; normalize so a trailing slash is not doubled or missing.
    outcome = await _post_hook_outcome(
        "notify.ntfy_failed",
        f"{base_url.rstrip('/')}/",
        payload,
        headers,
        request_timeout=_NTFY_ATTEMPT_TIMEOUT_SECONDS,
        topic=topic,
    )
    if outcome is SendOutcome.SENT:
        log.info("notify.ntfy", topic=topic, kind=kind.value, title=title)
    return outcome
