"""RuntimeAdapter factory."""

from __future__ import annotations

from pathlib import Path

from sova.agents.base import RuntimeAdapter
from sova.agents.claude_code import ClaudeCodeAdapter
from sova.agents.codex import CodexAdapter
from sova.utils.logging import get_logger

log = get_logger(component="agents.registry")

ADAPTERS: dict[str, type[RuntimeAdapter]] = {
    "claude-code": ClaudeCodeAdapter,
    "codex": CodexAdapter,
}

# A path used only to read off the first path component an adapter resolves
# its directories under (e.g. ".agents" from ".agents/skills"). Never touched
# on disk.
_ROOT_PROBE = Path("/__sova_project_root__")


def artifact_exclusion_prefixes() -> frozenset[str]:
    """Relative directory prefixes safe to treat as mirrored agent infrastructure, never the agent's own work.

    For the "did the agent leave work uncommitted?" checks in ``sova/core/steps/rearrange_commits.py`` and
    ``develop.py``. Computed from the live registry, so a new adapter's directory cannot be mistaken for uncommitted
    work.

    Always the whole directory, deliberately not only an adapter's ``skill_name_prefix`` entries:
    ``_mirror_runtime_skills()`` (``sova/git/worktree.py``) copies all of ``skills_dir()`` into every worktree,
    hand-written skills included.
    """
    prefixes: set[str] = set()
    for adapter_cls in ADAPTERS.values():
        adapter = adapter_cls()
        commands = adapter.commands_dir(_ROOT_PROBE)
        if commands is not None:
            prefixes.add(f"{commands.relative_to(_ROOT_PROBE).as_posix()}/")
        skills = adapter.skills_dir(_ROOT_PROBE)
        if skills is not None:
            prefixes.add(f"{skills.relative_to(_ROOT_PROBE).as_posix()}/")
    return frozenset(prefixes)


def create_runtime_adapter(runtime: str) -> RuntimeAdapter:
    """Resolve a ``RuntimeAdapter`` for an ``agent.runtime`` value.

    Unlike ``sova.ipc.runtime.create_runtime()`` this never raises: a value with no adapter of its own (unset,
    unrecognized, or "aider") falls back to ``ClaudeCodeAdapter``, so artifact installation keeps working.
    """
    cls = ADAPTERS.get(runtime)
    if cls is None:
        log.debug("agents.adapter_fallback", runtime=runtime)
        return ClaudeCodeAdapter()
    return cls()
