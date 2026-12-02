"""Whether a service manager (systemd, launchd) runs this process, read from the environment it sets.

The server's service integration (``sova.scheduler.service``) and run finalization (``sova.runs.finalize``) both
ask, so the check lives below both of them.
"""

from __future__ import annotations

import os

# Paths the service manager opened for stdout and stderr, exported by the unit or plist so SIGHUP can
# reopen them after a log rotation. Unset (journald, a terminal) means there is nothing to reopen.
STDOUT_LOG_ENV = "SOVA_SERVER_LOG"
STDERR_LOG_ENV = "SOVA_SERVER_ERR_LOG"


def is_service_managed() -> bool:
    """True when a service manager owns this process's log files (a log env var is set).

    SIGHUP is only taken over in that case. An interactive server keeps the default action, so closing
    its terminal still stops it instead of leaving a server on a dead tty that holds the port.
    """
    return bool(os.environ.get(STDOUT_LOG_ENV) or os.environ.get(STDERR_LOG_ENV))


def agents_outlive_server() -> bool:
    """True when a service manager runs this server, so a shutdown leaves its agents for the next one to adopt.

    Under systemd (``NOTIFY_SOCKET``) or launchd (the log env vars) the service restarts the server and
    startup recovery adopts what is still running. An interactive server (Ctrl+C, ``sova dashboard``) has no
    such successor, so it stops its agents on the way out instead of leaving them running unmanaged.
    """
    return bool(os.environ.get("NOTIFY_SOCKET")) or is_service_managed()
