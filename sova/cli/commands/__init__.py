"""Typer command implementations, registered by ``sova.cli.app``.

This package holds the ``sova`` CLI's own subcommands (``sova run``, ``sova server``, ...). Not to be confused
with ``sova.commands``, which manages the canonical slash-command templates installed into target projects
(catalog, distribution, manifest, staleness).

Allowed imports: every layer below sova.dashboard, plus the sibling layer sova.scheduler. Never sova.dashboard itself:
  only ``sova/cli/app.py`` composes it (the forbidden contract in ``pyproject.toml``).
Outside the layers contract (import-linter does not check these): sova.agents, sova.awareness, sova.commands,
  sova.knowledge, sova.mcp.
"""
