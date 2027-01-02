# Architecture

The rules an agent would otherwise break, one line each. How the parts work is in `docs/architecture/`, one file per entry (list or grep the folder; a new entry is a new file, with no index line to add), and the directory tree in `docs/ARCHITECTURE.md`.

## Agent Core (`sova/core/`, `sova/roles/`)
- **A step that edits the worktree sets `requires_tools = True`** and dispatches through `get_runtime()`; it fails fast when that runtime is unusable and never degrades to a text-only provider (full entry: docs/architecture/agent-dispatch-boundary.md).
- **Step gate checks (two-phase)**: `validate_output()` is fast and checks every form of change (unstaged, staged, commits ahead of base, untracked); heavy checks go in `verify_output()`. A step with no artefact sets `BaseStep.no_artifact`, else the base gate fails (full entry: docs/architecture/step-gate-checks.md).
- **Context persistence at step boundaries**: what a later step or a resume needs goes through `_sync_task_run_context()` (full entry: docs/architecture/context-persistence.md).
- **Address-review budget is a resolver state, not a separate gate**: change `resolve_next_action()`, never add a second check (full entry: docs/architecture/address-budget-resolver-state.md).
- **Automatic work leaves another login's PR or issue alone, through one ownership check**: `core/ownership.py:check_ownership()` gates the supervisor and `autonomous=True` starts (default); a person's start goes ahead; unknown owner fails open (full entry: docs/architecture/ownership-check.md).

## Dashboard (`sova/dashboard/`)
- **Design system**: colours, spacing and components come from `static/style.css` variables and the macros in `_components.html`; run `make css` after adding or removing a Tailwind class, since CI does not build the checked-in `static/tailwind.min.css` (full entry: docs/design-system.md, "SOVA Design System").
- **Dashboard services**: routers only translate HTTP, and a service never imports `app.py` or a router (full entry: docs/architecture/dashboard-services.md). Routers mount under `/api`, in a hub under `/p/{slug}/api` only (exceptions: docs/api-contracts-guidelines.md, "Router Organization"); the scheduler's endpoints live in `sova/scheduler/server.py`.
- **Route failures have one handler**: `create_app()`'s catch-all returns a fixed 500, and no error rides in a 200 body (full entry: docs/error-handling-guidelines.md, "Dashboard Route Failures").
- **Page modules**: a page's script is ES modules under `static/js/pages/<page>/`, started by its `index.js`; `actions.js` dispatches clicks (`data-action`, no inline `onclick`), server values come in one page-data block, and cross-module state goes through functions, never an exported `var` (full entry: docs/architecture/dashboard-page-modules.md).
- **One socket per tab**: subscribe with `subscribeSovaSocket()` (`core/socket.js`), never a `new WebSocket()`; `onFallbackPoll` runs only while the socket is down (full entry: docs/architecture/dashboard-one-socket.md).
- **Labels and colours have one source**: `sova.work.display` (client: `displayEntry()` on `window.SOVA_DISPLAY`); states resolve through `state_label()` and `state_color()`, and no page keeps its own table (full entry: docs/architecture/display-labels-and-colours.md).
- **Each kind of run has one name and colour**: `sova.work.display.RUN_ACTIONS` via `run_action(role, variant)`; `GET /work/history`'s SQL filter must agree with it (full entry: docs/architecture/display-run-actions.md).
- **Shared client helpers have one definition each**, in `js/core/` only (`escapeHtml`, `timeAgo`, `setText`, `renderSectionError`, `statusBadge`), and nothing calls them before load (full entry: docs/architecture/dashboard-client-helpers.md).
- **Every board action shows its running state and result on its card**: use `runTrackedAction()` (full entry: docs/architecture/work-board-action-state.md).
- **Navigation**: a new page goes in `NAV_PAGES` (`navigation.py`), which feeds the sidebar and the phone shell (full entry: docs/design-system.md, "Phone Shell").

## Config System (`sova/config/`)
- **Settings metadata registry**: every config field in `models.py` also has a `SettingMeta` in `settings_meta.py` (`requires_restart=True` when only a server start reads it); a new group also goes in `GROUPS`, `GROUP_ORDER` and one of `SECTIONS` (full entry: docs/architecture/config-section-two-registrations.md).
- **Enumerable settings** (`SettingMeta.options_source`): a setting whose values are only known at runtime, such as a model, sets `options_source` (`"llm"` or `"runtime"`), not a static `options` tuple (full entry: docs/architecture/config-enumerable-settings.md).
- **`load_config()` is cached**: call `invalidate_config_cache()` after a committed settings write (full entry: docs/database-guidelines.md, "Config Cache").
- **DB URL**: one database per project, never shared (full entry: docs/architecture/config-db-url.md).
- **Check worker cap**: a check SOVA spawns gets its environment from `scrub_check_env()` (git only: `scrub_orchestrator_env()`), which sets the pytest worker count for this agent (full entry: docs/testing-guidelines.md, "Running Tests").

## Model Selection System
- **Always pin explicit model IDs, never bare aliases** (`opus`, `sonnet`, `haiku`) in `agent.model`, `roles.*_model`, `oversight.analysis_model` and `agent.fallback_models`: an alias can move to a model that is unavailable on Vertex (full entry: docs/model-selection-architecture.md, "Routing and Discovery Summary").

## Rules Reviews Cite Most
- **Non-fatal side effects**: a tracker update, notification or telemetry write logs a warning with `exc_info=True` and never stops the main work (`docs/error-handling-guidelines.md`).
- **Test isolation patterns**: patch at the import site, clear module-level caches, never touch the real database (`docs/testing-guidelines.md`).
- **Subprocess safety**: argument lists, no shell; `shlex.quote` for any value shown in a command (`docs/security-guidelines.md`).

## Supporting Modules

What each `sova/` subpackage does, and why, is in `docs/architecture/`. Each topic below is the title of one file there:

- `sova/adapters/`
- `sova/llm/`
- `sova/git/`
- `sova/ipc/`
- `sova/agents/`
- `sova/knowledge/`
- `sova/utils/`
- `sova/work/`
- `sova/commands/`
- `sova/config/`
- `sova/db/`
- `sova/mcp/`
- `sova/supervisor/`
- Supervisor API caching layer
- `.claude/benchmark/`
- Benchmark logs are for interactive sessions only; must not double-count SOVA's own autonomous runs

## Key Design Decisions

The reasoning and the incident behind each decision are entries in `docs/architecture/` too. List or grep the folder for a topic before changing the behavior it describes.
