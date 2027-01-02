"""Run management: spawning agent processes, tracking them, finalizing their runs and chaining the next one.

One module per concern: ``lifecycle`` (start and stop), ``pool`` (the agent registry), ``finalize`` (what happens on
exit), ``handoff`` over ``handoff_store`` (role chaining), ``recovery`` (stale runs and issue-state rollback), ``adopt``
(agents a previous server left running), ``db`` (persistence), ``outcome`` (whether a run did what its role promised),
``gh_reads`` (PR and worktree head reads), ``restart_hold`` (holds automatic starts while the server runs old code), and
their helpers.

Allowed imports: sova.supervisor (its sibling layer) and every layer below it (sova.roles, sova.core, sova.work,
  sova.settings, sova.llm, sova.git, sova.ipc, sova.adapters, sova.db, sova.config, sova.utils). Code in the layers
  above is reached only through the hooks registered in ``sova.runs.hooks``.
Outside the layers contract (import-linter does not check these): sova.agents, sova.commands, sova.knowledge,
  sova.monitoring, sova.oversight.
"""
