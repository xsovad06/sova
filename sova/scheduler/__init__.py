"""Task scheduling and parallel execution.

Allowed imports: every layer below sova.dashboard, plus the sibling layer sova.cli. Only ``scheduler/server.py``
  imports sova.dashboard, to compose the app and guard the routes it mounts (the forbidden contract in
  ``pyproject.toml``).
"""

from __future__ import annotations

from sova.scheduler.server import SOVAServer, StopResult, read_pid_file, stop_server
from sova.scheduler.watch import WatchLoop

__all__ = [
    "SOVAServer",
    "StopResult",
    "WatchLoop",
    "read_pid_file",
    "stop_server",
]
