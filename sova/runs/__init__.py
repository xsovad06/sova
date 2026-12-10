"""Run management: spawning agent processes, tracking them, finalizing their runs and chaining the next one.

One module per concern: ``lifecycle`` (start and stop), ``pool`` (the per-project agent registry), ``finalize``
(what happens when a process exits), ``handoff`` (auto-spawning the next role) over ``handoff_store`` (handoff
persistence), ``recovery`` (stale-run recovery and issue-state rollback), ``adopt`` (re-attaching agents a
previous server left running), ``db`` (run persistence) beside ``outcome`` (whether a finished run did what its role
or command promised), ``gh_reads`` (the PR and worktree head reads both sides of that check make) and
``restart_hold`` (holding automatic starts while the server runs older code than its checkout), and their helpers.

Allowed imports: sova.supervisor (its sibling layer) and every layer below it (sova.roles, sova.core, sova.work,
  sova.settings, sova.llm, sova.git, sova.ipc, sova.adapters, sova.db, sova.config, sova.utils). Code in the layers
  above is reached only through the hooks registered in ``sova.runs.hooks``.
Outside the layers contract (import-linter does not check these): sova.agents, sova.commands, sova.knowledge,
  sova.monitoring, sova.oversight.
"""
