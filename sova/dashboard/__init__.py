"""SOVA dashboard web UI.

Nothing is re-exported here, because of circular imports with sova.core: import from the submodules.

Allowed imports: sova.supervisor, sova.runs and every layer below them (sova.roles, sova.core, sova.work,
  sova.settings, sova.llm, sova.git, sova.ipc, sova.adapters, sova.db, sova.config, sova.utils).
Outside the layers contract (import-linter does not check these): sova.a2a, sova.agents, sova.awareness,
  sova.commands, sova.knowledge, sova.monitoring, sova.oversight.
"""

from __future__ import annotations

__all__: list[str] = []
