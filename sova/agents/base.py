"""RuntimeAdapter abstraction: where a coding-agent runtime reads its artifacts from.

The installation-side counterpart of ``sova.ipc.runtime.AgentRuntime``, which decides how to *spawn* an agent. They are
separate because these directories are read by any tool of that runtime, interactive sessions included, not only by the
backend ``agent.runtime`` names. ``sova.commands.distribution`` does the rendering; this module only supplies target
directories and restriction rules.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sova.commands.catalog import CommandEntry


class RuntimeAdapter(ABC):
    """Where a given coding-agent runtime expects rendered artifacts."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Runtime identifier, matching ``AgentConfig.runtime`` (e.g. 'claude-code', 'codex')."""
        ...

    @abstractmethod
    def commands_dir(self, project_dir: Path) -> Path | None:
        """Directory this runtime reads workflow commands from, or ``None`` without a slash-command concept.

        Such a runtime (Codex) gets its commands through the provider-neutral ``AGENTS.md`` instead.
        """
        ...

    @abstractmethod
    def skills_dir(self, project_dir: Path) -> Path | None:
        """Directory this runtime reads reusable skills from, or ``None``."""
        ...

    @property
    def skill_name_prefix(self) -> str:
        """Prefix applied to every command-derived skill name this runtime installs; empty by default.

        For a runtime whose skills directory also holds independently maintained content under plain names (Codex's
        ``.agents/skills/``). A standalone skill of the shared ``skills/`` directory never gets it: it relies on the
        existing-content check of ``materialize_combined_skill_sources()``.
        """
        return ""

    def extra_skill_sources(self, canonical_commands_dir: Path) -> dict[str, str]:
        """Additional ``{skill_name: SKILL.md content}`` this runtime wants beyond the shared ``skills/`` directory.

        Empty by default; Codex renders every canonical command into a skill (``CodexAdapter``).
        """
        return {}

    def supports_command(self, entry: CommandEntry) -> bool:
        """Whether a canonical command applies to this runtime.

        A command with no ``runtimes`` restriction in its frontmatter
        applies everywhere. One that names a restricted list only applies
        to a runtime whose name appears in it.
        """
        if not entry.runtimes:
            return True
        return self.name in entry.runtimes
