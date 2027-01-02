"""Core workflow engine and execution context.

Nothing is re-exported here, because of circular imports with sova.dashboard: import from the submodules.

Allowed imports: the sibling layer sova.work, sova.settings, sova.llm, sova.git, sova.ipc, sova.adapters, sova.db,
  sova.config, sova.utils.
Outside the layers contract (import-linter does not check these): sova.commands, sova.knowledge.
"""

from __future__ import annotations

__all__: list[str] = []
