"""Hold automatic starts while the server runs older code than its checkout, and say so once (issue #1675).

``get_code_staleness().restart_required`` turns true when the checkout's HEAD has moved since the server started
(a ``git pull`` under a running server). New agents spawned then run the new code against a server, and an
in-process watch loop, still on the old one, so the server holds every start no person asked for until it is
restarted, and sends one ``NEEDS_HUMAN`` notification asking for that restart. A person's start (a resume they
asked for included) still goes ahead; an automatic start is held even when forced, and an automatic resume (network
self-healing) is held like any other automatic start. Health ``status`` is never changed: an external probe must not
restart a working server because of a pull.

The notification latch is process-wide, so the multi-project hub sends one notification for all its projects, and
it is never reset: a checkout that moves back and forth still notifies once per server process. A project whose
configuration enables no channel for the event does not use the latch up, so a later project's channel still sends.
"""

from __future__ import annotations

from pathlib import Path

from sova.config.models import ProjectConfig
from sova.ipc.notifications import NotificationKind, notify
from sova.utils.logging import get_logger
from sova.utils.version import get_code_staleness

log = get_logger(component="runs.restart_hold")

RESTART_REQUIRED_CODE = "restart_required"

_notified = False
_logged = False
# The (startup, checkout) SHA pairs whose first refusal was logged at info: the supervisor and recovery retry every
# tick, so later refusals for the same pair go to debug rather than flood the log for as long as the hold lasts.
_refusals_logged: set[tuple[str | None, str | None]] = set()


def _short(sha: str | None) -> str:
    return sha[:12] if sha else "unknown"


def restart_hold_refusal(*, autonomous: bool) -> dict | None:
    """The refusal for an automatic start (a resume or a forced start included) while a restart is required.

    None for a person's start (``autonomous=False``), the one start the hold lets through, or when no restart is
    required.
    """
    if not autonomous:
        return None
    staleness = get_code_staleness()
    if not staleness.restart_required:
        return None
    pair = (staleness.startup_sha, staleness.current_sha)
    log_refusal = log.debug if pair in _refusals_logged else log.info
    _refusals_logged.add(pair)
    log_refusal(
        "start.held_restart_required",
        startup_sha=staleness.startup_sha,
        checkout_sha=staleness.current_sha,
    )
    return {
        "error": (
            f"Automatic starts are held: the checkout moved to {_short(staleness.current_sha)} since the server "
            f"started on {_short(staleness.startup_sha)}. Restart the server (sova server restart)."
        ),
        "code": RESTART_REQUIRED_CODE,
    }


def automatic_starts_held() -> bool:
    """True while a restart is required, so a loop that dispatches on its own skips its pass."""
    return get_code_staleness().restart_required


def notify_restart_required_once(config: ProjectConfig, project_dir: Path | None = None) -> bool:
    """Send the one restart notification of this process when a restart is required; True when it sent it now.

    *config* is read only when the notification is sent, so a pass with nothing to send never touches it. The
    latch is set only when *config* enabled a channel for it, so a project with every channel off leaves the
    notification to the next project that has one.
    """
    global _notified, _logged
    if _notified:
        return False
    staleness = get_code_staleness()
    if not staleness.restart_required:
        return False
    if not _logged:
        _logged = True
        log.warning(
            "server.restart_required",
            startup_sha=staleness.startup_sha,
            checkout_sha=staleness.current_sha,
        )
    sent = notify(
        config.notification,
        "SOVA server needs a restart",
        (
            f"The checkout moved from {_short(staleness.startup_sha)} to {_short(staleness.current_sha)}. "
            "Automatic starts are held until the server restarts: sova server restart."
        ),
        kind=NotificationKind.NEEDS_HUMAN,
        group="sova-restart-required",
        project_dir=project_dir,
    )
    if not sent:
        log.debug("server.restart_required_no_channel", project_dir=str(project_dir) if project_dir else None)
        return False
    _notified = True
    return True


def reset_restart_notification() -> None:
    """Forget that the notification was sent and which refusals were logged (a test helper: process-wide state)."""
    global _notified, _logged
    _notified = False
    _logged = False
    _refusals_logged.clear()
