"""Codex's RuntimeAdapter: skills only, no slash-command directory."""

from __future__ import annotations

from pathlib import Path

from sova.agents.base import RuntimeAdapter
from sova.commands.skill_render import SKILL_NAME_PREFIX, render_codex_skills


class CodexAdapter(RuntimeAdapter):
    """Renders canonical commands and skills into Codex's ``.agents/skills/`` tree.

    Codex has no slash commands, so ``commands_dir()`` is ``None`` and every canonical command becomes a ``SKILL.md``
    package (``extra_skill_sources()``); ``_HEADLESS_PREAMBLE_CODEX`` (``sova/ipc/codex_runtime.py``) is the spawn-time
    counterpart.

    This repository's own ``.agents/skills/`` also holds hand-written skills under plain names, so command-derived
    entries are written as ``sova-<name>`` and can never collide with them. A standalone skill of the shared ``skills/``
    directory keeps its bare name and relies on ``materialize_combined_skill_sources()``'s existing-content check
    (docs/architecture/sova-agents.md).
    """

    @property
    def name(self) -> str:
        return "codex"

    def commands_dir(self, project_dir: Path) -> Path | None:
        return None

    def skills_dir(self, project_dir: Path) -> Path | None:
        return project_dir / ".agents" / "skills"

    @property
    def skill_name_prefix(self) -> str:
        return SKILL_NAME_PREFIX

    def extra_skill_sources(self, canonical_commands_dir: Path) -> dict[str, str]:
        return render_codex_skills(canonical_commands_dir, supports=self.supports_command)
