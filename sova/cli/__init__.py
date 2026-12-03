"""SOVA command-line interface.

Allowed imports: every layer below sova.dashboard, plus the sibling layer sova.scheduler. Only ``cli/app.py`` imports
  sova.dashboard, to compose the app and register its run hooks (the forbidden contract in ``pyproject.toml``).
Outside the layers contract (import-linter does not check these): sova.agents, sova.awareness, sova.commands,
  sova.knowledge, sova.mcp.
"""

from __future__ import annotations

from sova.cli.app import app

__all__ = [
    "app",
]
