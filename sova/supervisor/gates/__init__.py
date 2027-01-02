"""Gate checks for the task progression engine: each returns a BlockReason when its precondition fails, else None.

Allowed imports: sova.supervisor, its sibling layer sova.runs and every layer below them (sova.roles, sova.core,
  sova.work, sova.llm, sova.git, sova.ipc, sova.adapters, sova.db, sova.config, sova.utils).
Outside the layers contract (import-linter does not check these): sova.commands, sova.knowledge.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BlockReason:
    gate: str
    detail: str
