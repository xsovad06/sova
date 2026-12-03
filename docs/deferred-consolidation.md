# Deferred Consolidation Work

This file records the work that audit-driven consolidation passes chose not to do, so a pull request
that lands one slice of an issue does not close the rest by accident. It lists what is outstanding and
the behaviour changes of the slices that landed; the commit log and the pull request bodies describe the
rest.

`docs/HEALTH-AUDIT.md`, which the audit issues cite, is a transient local artifact: it is gitignored and
deleted once every issue it tracks is resolved. It cannot ride a pull request, so what must outlive it
is recorded here instead.

## Shared helpers, UTF-8 file I/O and layering (issue #1213)

The first slice landed process liveness, the shared fence stripper, closing-keyword pattern and duration
helpers, `resolve_project_dir()`, explicit UTF-8 text I/O with the `file-encoding` invariant, unreadable
handoff reporting, the structlog migration, timezone-aware awareness timestamps and the event-loop fixes.
The second slice landed the import-layering contract (`import-linter`, `[tool.importlinter]` in
`pyproject.toml`, run by `make lint` and CI; layout in `docs/architecture-deep-dive.md`, "Target layout"),
the hoist of the lazy `load_config` and `get_session` imports that guard no cycle, the move of the Codex
runtime to `sova/ipc/codex_runtime.py`, and an `Allowed imports:` line in every `sova/` `__init__.py`.
The issue stays open for the items below. A pull request for a slice references the issue as
`Part of #1213`, never `Closes #1213`.

### Deferred items

| Item | Why it is deferred | What closes it |
|------|--------------------|----------------|
| Remove the upward imports left in the `ignore_imports` baseline | #1274 removed every entry that pointed into `sova.dashboard` and locked that edge with a `forbidden` contract. What is left: `core` reaching `runs.lifecycle`, `roles.reviewer` and the supervisor quota and throttle helpers, `adapters`, `git` and `utils.gh` reaching `supervisor.github_quota`, the dashboard importing three `sova.cli.commands` modules, `config` reaching `db` and `llm`, and `utils.diagnostics`, `utils.env` and `utils.mcp_config` reaching up | A later consolidation issue per group: delete each baseline entry as its import goes (an entry that no longer matches fails CI, so the baseline can only shrink) |
| Put `sova.runs` below `sova.supervisor` | The two share a layer because `sova.runs` imports `supervisor.suitability`, `labels`, `network_health`, `pr_throttle` and `dependency_graph`, and the supervisor imports run management (`gates.budget`, `progression`, `watchdog`). #1274 checked whether moving the dashboard's supervisor state into `sova/supervisor/` changes that: it does not, since `supervisor_service` was in neither direction. It did remove `dependency_graph`'s import of the dashboard, so those five helpers, with `github_quota` and `coderabbit_quota` that they import, now import nothing above `runs` | Move that seven-module group below `runs` (the same group the `core.steps.create_pr`, `adapters.github`, `git.pr` and `utils.gh` baseline entries reach), then split the layer line |
| Delete the `sova/git/operations.py` re-export facade | 46 modules and tests import through it; it is not part of the dashboard edge #1274 covered | A change that retargets each caller to `sova.git.branch`, `pr` or `rebase` and deletes the facade |
| Split the remaining god modules: `llm/client.py`, `runs/recovery.py`, `core/workflow.py`, `dashboard/services/setup_service.py`, `git/worktree.py` | Each split needs its own seam analysis | One change per module; #1386 covers `runs/recovery.py` and the rest of the `sova/runs/` decomposition |
| Give the underscore-private `sova.ipc` names other packages import public names: the Codex helpers `sova/roles/reviewer.py` imports (`_codex_exec_args`, `_resolve_codex_api_key`, `_resolve_codex_cost_source`), `_codex_extra_env` from `sova.ipc.codex_runtime` and `_PIPELINE_ROLES` from `sova.ipc.runtime`, both imported by `sova/runs/lifecycle.py` | They are underscore-private names reached across a package boundary, a coupling that predates the Codex move; the move left it as is | A change that renames them in `sova/ipc/codex_runtime.py` and `sova/ipc/runtime.py` (or exposes one public function each caller uses) and updates `reviewer.py`, `sova/runs/lifecycle.py` and their tests |

### Interface changes in the dashboard edge removal (#1274)

Nothing outside `sova/dashboard/` imports it except the four composition-root edges (`cli.app` and `scheduler.server`),
and the `forbidden` contract in `pyproject.toml` keeps it that way. No behaviour changed: `sova config get/set`
output, `SettingMeta` content, the settings page and every log component and event name are as they were. What
changed for callers and tests:

- **Settings.** The registry moved whole to `sova/config/settings_meta.py`, with `META_BY_KEY` and `REGISTRY` public and
  the reload classification (`RESTART_REQUIRED_PREFIXES`, `RELOAD_PREFIX_MAP`, `match_reload_target()`,
  `key_requires_restart()`) beside it. `CONFIG_LOAD_ERRORS` is in `sova.config.db_loader`. `ROUTING_KEYS`, `SHORT_NAMES`
  and `is_short_name()` are in `sova.llm.routing`, and `pin_to_configured_model()` lost its underscore. A new layer,
  `sova/settings/`, holds the validated reads and writes: `store.py` (everything in `settings_service` but the reload
  dispatch, the installation diff, invariants, persona detection and the Models view payload, with `flatten_dict()`
  public), `short_names.py`, `model_profile.py` and `model_catalog.py` (the old `model_profile_service` and
  `models_service`, whole). Tests that patch `load_config` for a write patch `sova.settings.store`, and ones that
  patch it for a reload patch `sova.dashboard.services.settings_service`; a test of `POST /settings/models/pin`
  patches both, since `pin_catalog()` stays in the dashboard. The router imports `store` and tests that replace its
  service patch `sova.dashboard.routers.settings.store`. Two `utils.diagnostics` baseline entries were re-keyed to
  the new modules, the one place the pin gained lines.
- **Supervisor.** The plan store, planner health and the decision log reads are `sova/supervisor/decisions.py`; the
  dashboard router imports it as `supervisor_decisions`. `supervisor_service` keeps plan execution, the queue and the
  CI budget payload.
- **Specs.** `spec_service` re-exports nothing from `sova.core.spec_utils`, whose `specs_dir()`, `parse_spec()` and
  `extract_open_questions()` are public; patch `sova.core.spec_utils.read_spec`, which every caller reads at call time.
- **The rest.** `sova/adapters/starter_milestones.py`, `sova/monitoring/system_metrics.py` (with
  `sova.runs.pool.get_project_agents()` public; `sova.monitoring` now imports `sova.runs`),
  `sova/oversight/fleet.py` (the old `fleet_service`, whole), `sova/awareness/dependency_scan.py` (the dashboard keeps
  `get_project_snapshot()` and the JSON shapes), `sova/db/health.py` (`check_db_health()`) and `sova/utils/origin.py`
  (the CSRF names, `is_loopback_host()`, `format_host()`, `strip_brackets()` and `LOOPBACK_HOSTS`).

### Interface changes in the work package move (#1272)

`feed_service`, `work_state`, `work_verdict` and `pr_service` moved into `sova/work/` (`feed.py`, `state.py`,
`verdict.py`, `pr_state.py`), a sibling of `sova.core` in the layers contract, and the 16 baseline entries
they carried are gone. No resolver, verdict, PR-state or feed logic changed, and the log component and event
names stay as they were (`dashboard.pr_service`, `dashboard.feed`). What changed for callers and tests:

- The helpers callers outside `sova/work/` use are public: `build_pr_facts()` (the supervisor), and
  `get_actions()`, `build_action()`, `sort_items()` and `fetch_sova_verdicts()` (the dashboard's work items,
  which imported them privately from `work_state` and `work_verdict` before the move; the spec had named only
  `_build_pr_facts`). `extract_all_linked_issues()` and `closing_references()` lose their underscore copies:
  the Work board called them through public aliases, now the functions themselves are public.
  `work_item_service` re-exports nothing from `sova.work` (callers and tests import `sova.work.state` and
  `sova.work.verdict` themselves), and compares a run's status with `TaskStatus.AWAITING_APPROVAL` directly.
- `sova.work.pr_state.list_open_prs_with_state()` takes `default_project_dir` instead of reading the
  dashboard's startup default. No dashboard module of the old name is left: each dashboard caller passes
  `get_default_project_dir()` itself, and every caller outside the dashboard (the PR monitor, the planner,
  progression) passes its project explicitly, so the resolved project is the one it was before the move.
  Tests patch `sova.work.pr_state.list_open_prs_with_state`, except where a module binds the name at import
  (`routers/prs.py`), which they patch there.
- `FeedService` moved whole, `history_page()`, `prune_old_events()` and `to_sse()` included, so the feed has
  one module.

### Behaviour changes in the second slice

None intended: the hoists, the Codex move and the docstrings change no logic, and the Codex runtime keeps
its `ipc.runtime` log component. Two test-facing changes follow from them. A test that patches
`sova.config.loader.load_config` or `sova.db.session.get_session` must patch the importing module once that
module hoists the import (`tests/test_patch_targets.py` fails on a stale target), and the Codex names
(`CodexRuntime`, `_codex_exec_args`, `_probe_codex_auth` and the rest) are importable from
`sova.ipc.codex_runtime`, not `sova.ipc.runtime`.

### Behaviour changes in the first slice

These are intended, and each is pinned by a test, but the issue's "no behaviour change" constraint
means they are recorded here rather than left implicit.

- `is_process_alive()` treats a `PermissionError` as alive (the process exists, under another user).
- `CLOSING_KEYWORDS` covers all nine GitHub closing forms, so a PR body that writes `Fix #42` is a
  closing reference to every reader. A numeric issue needs the `#`; a Jira key does not.
- In single-project mode `GET /api/roles/commands` now reports the default project's installed commands
  and drift metadata, where it used to serve the canonical catalog alone. With no project selected it
  still ignores the working directory.
- A handoff file that parses as a JSON object but fails `DashboardHandoff` validation is still rendered
  by the dashboard, and is now also listed in `schema_invalid_handoffs` and named by the sidebar banner,
  because the supervisor and the auto-handoff skip it.
- The project registry refuses to rewrite a file that exists but cannot be read, and the dashboard
  reports that as a 409 naming the file. Writes go through `write_text_atomic()`.

### Known gaps in the first slice

- `extract_json()` still has its own search for a fence in the middle of prose, or for prose after the
  closing fence. A response that is wrapped in one fence goes through `strip_code_fences()`, so the two
  helpers agree on every wrapper shape; the prose-tolerant search is the one deliberate difference,
  because `strip_code_fences()` does not tolerate text outside its fence.
- The work package move landed in #1272, `control_service` was deleted in #1273, and #1274 removed the imports of `sova.dashboard` from outside it; the rest of the baseline is the first deferred item above.
