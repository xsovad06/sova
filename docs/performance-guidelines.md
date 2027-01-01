# Performance Guidelines

Timeout values, cache patterns, concurrency limits, and async conventions in the SOVA codebase.

## Timeout Hierarchy

All configurable timeouts cascade from SOVA config or env vars (`SOVA_` prefix).

| Layer | Default | Config Key | File |
|-------|---------|------------|------|
| Shell commands | 300s | hardcoded | `sova/utils/shell.py` |
| LLM invoke | 600s | hardcoded | `sova/llm/client.py` |
| Pipeline step hard timeout (normal tier) | 1800s | `agent.step_timeout_normal` | `sova/config/models.py` |
| Pipeline step hard timeout (complex tier) | 2700s | `agent.step_timeout_complex` | `sova/config/models.py` |
| Direct LLM invoke inside a step | 1800s | `agent.step_timeout` (legacy) | `sova/config/models.py` |
| Pipeline steps (git/API) | 15-120s | hardcoded per step | `create_pr.py` |
| Develop step (normal tier) | 2400s | `develop.step_timeout_normal` | `sova/config/models.py` |
| Develop step (complex tier) | 3600s | `develop.step_timeout_complex` | `sova/config/models.py` |
| Develop check phase | 600s | `develop.check_timeout` | `sova/config/models.py` |
| Wait for the machine-wide full-check turn (on top of the step's deadline) | 7200s | `develop.check_queue_timeout` | `sova/config/models.py` |
| Render of generated files after a sandboxed agent call (on top of the step's deadline) | 300s | Hardcoded (`RENDER_TIMEOUT_SECONDS`) | `sova/core/render.py` |
| Develop LLM fix | 600s | `develop.fix_timeout` | `sova/config/models.py` |
| Develop max fix time | 1800s | `develop.max_fix_time` | `sova/config/models.py` |
| Develop task fetch (spec-freshness fallback) | 15s | `develop.task_fetch_timeout` | `sova/config/models.py` |
| Validate and CI-fix hook execution | 120s | `validation.hook_timeout` | `sova/config/models.py` |
| Validate LLM fix | 600s | `validation.fix_timeout` | `sova/config/models.py` |
| Watchdog warning and kill for time on one step | 45 and 60 min, or later (below) | `watchdog.step_warn_minutes`, `watchdog.step_kill_minutes` | `sova/config/models.py` |
| CI polling max wait | 1500s | `ci.max_wait` | `sova/config/models.py` |
| CI poll interval | 60s | `ci.poll_interval` | `sova/config/models.py` |
| CI no-checks grace | 120s | `ci.no_checks_grace_period` | `sova/config/models.py` |
| External review poll | 30s | `external_reviews.poll_interval` | `sova/config/models.py` |
| External review timeout | 15s | `external_reviews.timeout` | `sova/config/models.py` |
| Agent graceful stop | 10s | hardcoded | `sova/ipc/control.py` |
| MCP operator tools connect timeout | 3s | `CONNECT_TIMEOUT_S` | `sova/mcp/operator.py` |
| MCP operator tools read timeout | 30s | `READ_TIMEOUT_S` | `sova/mcp/operator.py` |
| MCP operator read tools overall deadline | 30s | `READ_TOOL_DEADLINE_S` | `sova/mcp/operator.py` |
| Conversation file tools overall deadline | 30s | `DEADLINE_S` | `sova/git/tracked.py` |
| Watch veto window | 30s | `watch.veto_seconds` | `sova/config/models.py` |

### Per-tier step timeouts

`WorkflowEngine._step_timeout()` selects an explicit base timeout per complexity tier instead of multiplying a single base. TRIVIAL, SIMPLE, and MODERATE (and unset/unknown complexity) map to the "normal" tier; COMPLEX and EPIC map to the "complex" tier (both share one base: EPIC is rare enough that a separate tier isn't warranted today).

| Config Key | Normal default | Complex default | Applies To |
|------------|-----------------|------------------|------------|
| `develop.step_timeout_normal` / `develop.step_timeout_complex` | 2400s | 3600s | `develop` step only |
| `agent.step_timeout_normal` / `agent.step_timeout_complex` | 1800s | 2700s | every other step except `monitor_ci` |

`monitor_ci` is excluded from per-tier scaling entirely: its timeout is always `ci.max_wait + 120`, regardless of complexity tier. With `ci.full_suite_label` set, `resolve_external_reviews` gets `ci.no_checks_grace_period` plus two CI polls on top of its base, the longest it waits for the head's checks (only when a bot's change request could be dismissed).

The develop step's `/develop` invocation is capped by the flat legacy `develop.step_timeout` (2400s), not the per-tier base above: making it tier-aware would let a COMPLEX run's LLM invocation consume the entire widened `develop.step_timeout_complex` hard timeout, leaving the inner check/fix loop no headroom to actually use the extra budget. Within that cap, `_initial_develop_timeout()` (issue #1064) sizes the call to the step's remaining deadline minus one unmeasured worst-case fix cycle (`_worst_case_cycle_seconds()`, the same formula `_check_loop_budget()` uses), floored at 600s, so an overlong call ends as an attributable develop error rather than `step_hard_timeout`; at defaults that is about 1135s on the normal tier and 2335s on the complex tier. With no engine deadline, a deadline capped by the runaway guard, `develop.max_fix_cycles = 0`, or no check command (`check_cmd` empty and no `Makefile`), there is no cycle to reserve for and the call keeps `develop.step_timeout`. A timed-out initial call fails with a `develop_llm_timeout (budget Ns):` marker (`format_develop_llm_timeout()`) and commits the worktree's partial work through `preserve_step_partial_work()`, the same helper the engine's outer timeout uses (the number in the marker is the call's budget, not elapsed time; a failed commit is logged and never replaces the marker, and the commit is left to the engine when under 30s of step time remain).

The legacy `develop.step_timeout` / `agent.step_timeout` fields still exist with unchanged defaults, and are independent config values from the per-tier fields: no value is inherited between them. `agent.step_timeout` is still read directly by steps that invoke the LLM outside `_step_timeout()` (`research.py`, `spec.py`, `rearrange_commits.py`, `confidence_score.py`, `address_review.py`, `sova/mcp/tools.py`); `develop.step_timeout` is read directly by `DevelopStep` for its own `/develop` invocation. A project that wants to raise the develop step's outer hard timeout must set `develop.step_timeout_normal` / `develop.step_timeout_complex` explicitly (or `SOVA_DEVELOP_STEP_TIMEOUT_NORMAL` / `SOVA_DEVELOP_STEP_TIMEOUT_COMPLEX`); the legacy field's value is not carried over automatically. The `agent.step_timeout_normal` / `agent.step_timeout_complex` pair is likewise settable via `SOVA_AGENT_STEP_TIMEOUT_NORMAL` / `SOVA_AGENT_STEP_TIMEOUT_COMPLEX`; like every `SOVA_<SECTION>_<FIELD>` env var, each one beats a TOML or database value for the same field (`sova/config/loader.py:_apply_env_overrides()`). Only `gt=0` is enforced on the per-tier fields; there is no upper bound and no cross-field ordering check between `_normal` and `_complex`, and `develop.step_timeout_complex`'s default (3600s) intentionally exceeds `agent.step_timeout_complex`'s default (2700s) unclamped, per the "specific setting wins" rule documented on `WorkflowEngine._step_timeout`.

The complexity *multiplier* (`sova.llm.complexity.complexity_multiplier`: 1.5x for COMPLEX, 2.0x for EPIC, capped at 3.0x) still exists and is still used, but only by the wall-clock runaway guard (`_check_runaway_guard`, `_effective_step_timeout`) to scale `runaway.max_run_wall_clock_seconds`. It is no longer read by `_step_timeout()` itself.

### The watchdog waits for the step's own limit

The agent watchdog (`watchdog.enabled`) is the backstop for a step the engine failed to end. It warns at the later of `watchdog.step_warn_minutes` (45) and the attempt's own limit, and kills at the later of `watchdog.step_kill_minutes` (60) and that limit plus 10 minutes. The settings can therefore delay a kill, never bring it before the step's own limit.

- **The limit comes from the engine**: `WorkflowEngine._attempt_limit()` adds up what one attempt may take (`_effective_step_timeout()`, the gate check, and the verification of a step that has one, so `validate` gets about twice its step timeout). `_create_step_execution()` stores it in `TaskRun.assessment_json` (`sova/core/step_limit.py`) with the attempt's row. Never work the limit out again in the watchdog.
- **Each attempt has its own count**, from when a scan first saw it. The stored start is not used: the engine's clock stands still while the machine sleeps, and wall-clock time does not. Waits for the full-check turn are left out (docs/testing-guidelines.md, "Running Tests").
- **An attempt with a stored limit is killed only after a warning**, even when the two settings are the later thresholds: scans are `watchdog.check_interval_seconds` (600) apart, so one can miss the minutes between the warning and the kill. The first scan past the kill threshold then warns and the next one kills.
- **No stored limit** (a run started by an older SOVA, an unreadable record): the two settings alone decide, and a scan that missed the minutes between them kills without a warning.

### Partial work preservation

When a step times out, `WorkflowEngine._preserve_partial_work_on_timeout()` stages and commits any changes (via `git add -A` excluding suspicious paths and agent files, so tracked and new untracked files are both preserved; an edit to a file the project tracks under an agent note name, or a staged move to such a name, counts as work) in `sova.git.worktree.preserve_partial_work()`, using a conventional-commit message (`chore(core): preserve partial work from <reason>`) so the commit itself passes `invariants/commit-format.sh`, unlike the earlier `wip:` message that made this function stage-only for a time. Committing (rather than leaving the work staged) means it survives worktree cleanup and the stash cycles the next retry attempt runs. The `StepResult.partial_work` flag is set to `True`; it has no consumer today (not persisted, not surfaced by any dashboard route or template). A second timeout in the same run and step amends that commit while it is still HEAD and unpushed, rather than adding one, and the develop step turns such commits back into staged changes before it runs the project's check (see docs/architecture-deep-dive.md, "Partial work preservation on timeout").

### Timeout conventions

- Use `asyncio.timeout()` (Python 3.11+) for new code, not `asyncio.wait_for()`
- Always kill the subprocess on timeout: call `proc.kill()` then `await proc.wait()`
- Agent stop escalates SIGTERM to SIGKILL after timeout (`sova/ipc/control.py`)
- Steps that invoke Claude CLI directly (outside `_step_timeout()`, e.g. `research.py`, `spec.py`) pass `timeout=ctx.config.agent.step_timeout` (the legacy, unscaled field); `develop.py` caps its `/develop` call at `ctx.config.develop.step_timeout`, its own legacy unscaled field, for the same reason (shortened to leave a fix cycle, see above)
- `review.py` (the review before the first push) runs under the step's own per-tier deadline (`ctx.step_time_remaining`, set from `WorkflowEngine._step_timeout()`) less a 90s reserve, never `agent.step_timeout`. A review that runs out of time ends as `unavailable`, not as a failed step: the run goes on to push, and the reviewer after CI reviews as a first review
- Steps with their own config keys (develop, validation, CI) use those specific timeouts
- Pipeline step hard timeouts (`WorkflowEngine._step_timeout()`) select a per-tier base (see "Per-tier step timeouts" above) instead of applying the complexity multiplier; only the wall-clock runaway guard still uses the multiplier

## Database Session Management

- `expire_on_commit=False`: objects remain accessible after commit without re-query
- SQLite: `check_same_thread=False` for async multi-threaded access
- After Alembic migrations on file-backed SQLite, `await engine.dispose()` clears stale schema cache
- Always use context manager: `async with await get_session() as session:`

For multi-project mode, `get_session(project_dir=...)` returns a session from a per-project engine stored in `_engines: dict[str, tuple]`.

## Caching Strategies

### Mtime-based file caches

Used by dashboard services that read project files. Check `stat().st_mtime` before re-parsing.

| Cache | File | Key Type | Invalidation |
|-------|------|----------|--------------|
| Handoff files | `sova/runs/handoff_store.py` | `{project_dir}:{issue}` | mtime comparison |

Tests MUST monkeypatch `handoff_store.current_project_dir` to `tmp_path` and may need to clear `_handoff_caches` between test cases.

### TTL caches

PR synthesis and issue-PR lookups in `sova/runs/recovery.py` use `time.monotonic()` with a 60-second TTL (`_SYNTHESIS_TTL_SECONDS = 60`, `_check_ttl_cache()`). Use `time.monotonic()` (not `time.time()`) for TTL checks: immune to clock skew.

The Agents page Tasks list reads two 120-second caches: `queue_service._queue_cache` (the adapter's sorted task list) and `pr_state._pr_cache` (open PRs). Cache only the remote round trip, never local data derived alongside it: `get_priority_queue()` rebuilds `last_run` (DB) and `spec_status` (spec files) on every call, because baking them into the cached entry hid a finished run's `awaiting_approval` status for the full TTL (#1149). Agent finalization drops both caches (`invalidate_queue_cache()`, `invalidate_pr_cache()`) and broadcasts an `agent_finished` WebSocket event after the agent leaves `pa.agents`, which the Agents page answers with a debounced work-items refetch. Both caches also carry a generation counter (`_queue_cache_generation`, `_pr_cache_generation`), bumped alongside the pop: a fetch already in flight when invalidation fires captures its generation via `setdefault` before awaiting and skips caching its result if the generation moved, so it can't resurrect the pre-invalidation data for the rest of the TTL (#1149, PR #1152).

Key a cache of tracker or GitHub data by repository and, where the answer depends on the account, by `github_user`. Guard it with a single-flight lock that checks the TTL again inside, and clear it on every path that changes the data.

### LRU caches

`@lru_cache(maxsize=1)` on the schema loaders in `sova/core/schemas/__init__.py` and the version reads in `sova/utils/version.py`: results that never change while the process runs. The command catalog does change when a command file is edited, so `get_available_commands()` (`command_catalog_service.py`) caches per project for 30 seconds instead.

## Concurrency Control

### Semaphore-based slot limits

| Scope | Default | Config | File |
|-------|---------|--------|------|
| Parallel agents (`sova parallel`) | 2 | `max_parallel_agents` | `sova/cli/commands/run.py` |
| Per-project agent slots | 3 | `max_concurrent` in ProjectAgents | `sova/runs/pool.py` |
| Batch triage | 3 | per-batch `max_concurrency` | `sova/dashboard/services/batch_service.py` |
| Batch harden | 2 | per-batch `max_concurrency` | `sova/dashboard/services/batch_service.py` |

Pattern: `async with semaphore:` before spawning work. Per-issue dedup (`_check_issue_conflict()`) runs independently of slot checks.

A decision that is carried out in a later pass reads the state again and runs `check_already_running()` first.

### Background task lifecycle

All `asyncio.create_task()` calls must be tracked to prevent GC collection:

```python
# Pattern 1: Named attribute (scheduler, sweep loops)
self._watch_task = asyncio.create_task(self._run_watch_loop())

# Pattern 2: Set with discard callback (fire-and-forget)
_background_tasks: set[asyncio.Task] = set()
task = asyncio.create_task(coro)
_background_tasks.add(task)
task.add_done_callback(_background_tasks.discard)
```

Always pass `return_exceptions=True` to `asyncio.gather()` during cancellation.

## Bounded Buffers

| Buffer | Max Size | TTL | File |
|--------|----------|-----|------|
| Agent output lines | 5000 | n/a | `sova/runs/pool.py` (`deque(maxlen=5000)`) |
| Recently completed agents | 5 | 30s | `sova/runs/pool.py` (`RECENTLY_COMPLETED_TTL`) |
| Completed batches | 50 | n/a | `batch_service.py` (`_MAX_COMPLETED_BATCHES`) |

## Dashboard Polling Intervals

Frontend JS polls these endpoints on fixed intervals (in `sova/dashboard/static/js/core/`):

| Poll Target | Interval | Endpoint |
|-------------|----------|----------|
| Batch progress | 5s | `/api/queue/batch/{batch_id}/status` (`/api/queue/batch/active` once, to find a running batch) |
| Connectivity banner | 15s | `/api/health/connectivity` |
| Restart banner | 15s | `/api/health` |

The server probes GitHub every 15 s (`_GITHUB_PROBE_INTERVAL`, `routers/agents.py`) for each project with a visible Work tab connected, and not at all otherwise: a conditional `gh api` read of the PR and issue lists whose 304 costs no rate limit, so a change made on GitHub reaches the board in about 20 s without shortening any cache TTL (docs/api-contracts-guidelines.md, "Status Socket Messages").

Agent activity, handoff state and feed events are not polled while the tab's socket is up: they arrive over the shared `/ws/agents/status` socket (`subscribeSovaSocket()`, `static/js/core/socket.js`). Each subscriber's `onFallbackPoll` runs at once when the socket goes down and then every 30 s (`SOVA_SOCKET_FALLBACK_MS`, or the subscriber's own `pollIntervalMs`: the Agents grid keeps 2 s and the run page, `pages/run_detail/run.js`, 5 s) until it reconnects; a (re)connect runs `onOpen`, the catch-up fetch. The socket closes while the tab is hidden, and the hub's liveness watchdog closes one silent for 20 s (it checks every 5 s, so 20 to 25 s). On the server one producer per project serves every tab, so the work scales with projects, not tabs: `activity` is rebuilt every 2 s tick and `handoff` every third tick, and each is broadcast only when its serialized payload differs from the last one sent. The work items are rebuilt on the first tick and every 30th (about a minute) while a socket is open. Both builds run in a task beside the tick, never inside it (a lapsed synthesis cache makes the handoff wait seconds on GitHub, and the activity build reads metrics and the DB), so a slow build never delays `status_update`; a build still running at its next tick is not started again. The producer runs in the project context of its group's project dir, never in whatever context is ambient.

A page whose list can age (the PR tracker, the supervisor page's Up next) reports each refresh with `markRefresh(key, ok, staleAfterMs)`; the element `<key>-stale` then shows "Updated 1m 35s ago, retrying" as soon as a refresh has failed and until the next success, and also once the last success is older than `staleAfterMs` (which is how a channel that merely goes silent is caught), so a failing channel never leaves old data looking current. A failed refresh keeps the last good list on screen (the marker gives its age); only a page with nothing loaded yet shows the failure in place of the list. A refresh that can overlap itself (work items, kanban) is single-flight: a trigger arriving mid-fetch runs exactly one more fetch after it, and the work-items fetch is aborted after 15 s so a hung request cannot block later ones. A subscriber that passes `freshnessKey` is marked fresh only by a message whose `type` is in its `freshnessTypes` (default `['status_update']`): a `feed`, `activity` or `*_unavailable` message says the socket is up, not that this subscriber's value is current, and a status outage with feed events flowing must still age the marker. The silence check (older than `staleAfterMs`) is skipped while the tab is hidden, since the polls and the socket are suspended on purpose; an explicit failure still shows. Work items and the kanban board do not poll while the socket is up: the socket open is the first load and every return to the tab, `work_items_changed` (or, for the kanban, a change in the active runs' id, status, step or cost) reloads, and the hub's 30 s `onFallbackPoll` runs only while the socket is down. A status tick that shows no change keeps their marker current; a fetch that failed with the socket up is retried by a later tick, at most every 10 s, and a snapshot whose own latest rebuild failed (`snapshot.refresh_failed`) is shown as stale. A failed kanban refresh keeps the last good board (only a kanban with nothing loaded shows the failure) and starts no retry timer: the next change message reloads it, or the 30 s fallback poll while the socket is down, and its fetch is aborted after 15 s like the work-items one. The sidebar versions its state: a catch-up fetch whose answer lands after a newer socket push is dropped, `handoff_unavailable` marks the handoff unknown without a refetch (every open tab refetching would hit the failing dependency at once), and `window._sovaActiveAgents.ts` means "last verified" (refreshed by every `status_update` unless the last activity answer failed). A step-less run's badge names its action and shows the elapsed time as a ticking `.sova-status-elapsed` span, never as text frozen at render. The Work header's CodeRabbit tile adds no poll: it reads `GET /quota/coderabbit` when the socket opens and when an agent finishes, and that endpoint answers from the stored count at once while `start_background_sync()` refreshes a count older than the 5-minute sync cache (single-flight per repository, never awaited by the request, and never started for a project that does not list CodeRabbit in `external_reviews.tools`). A sync that fails writes no cache entry and so stays stale: `start_background_sync()` therefore starts none within 60 s of the last attempt or while the GitHub rate-limit tracker is cooling down, so a refused GitHub is not asked again on every request. The star count behind the limit is fetched by the same sync; a gate caller in a process that never synced (a spawned run, a server just restarted) fills an empty cache itself through `get_quota_status()` (single-flight, the same 60 s retry backoff, feeding the rate-limit tracker), while the dashboard's status read passes `fetch_stars=False` and answers from the cache. `POST /quota/coderabbit/sync` stays for an explicit refresh.

When polled state disappears, the JS handler must actively clear `innerHTML` or set `hidden`. Orphaned panels persist until page reload otherwise.

## Blocking I/O in Async Context

File reads in async endpoint handlers must be offloaded via `asyncio.to_thread()`:

```python
entries = await asyncio.to_thread(parse_large_file, path)
```

No service currently needs this: small JSON reads (`handoff_service.py`, `settings_service.py`) are fast enough to run inline, but offload any larger parse.

## Subprocess Streaming

LLM output uses JSONL streaming (`--output-format stream-json`). Reads stdout line-by-line without buffering. No active timeout on streaming reads: process lifetime and budget checks govern total duration. Dashboard agents capture output into a bounded `deque(maxlen=5000)`.

## Scheduler Polling

The watch loop (`sova/scheduler/watch.py`) uses interruptible waits:

```python
await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
```

Active interval: 300s (`watch.interval_active`), idle interval: 1800s (`watch.interval_idle`). Allows immediate shutdown via `_stop_event.set()`.

## Health and Metrics

On macOS, memory in use is `total - available`: psutil's `used` leaves out wired and compressed memory.

`GET /api/health` is the liveness and readiness signal: HTTP 503 when `degraded` (stalled watch loop, a stalled hub daemon, or a database probe that fails or exceeds its 2s bound), 200 otherwise, with the same JSON body either way. The systemd watchdog ping (`sova/scheduler/service.py`) is gated on process liveness only (the event loop answers), from its own task that pings every `WatchdogSec / 4` on a fixed monotonic schedule (a probe's duration is never added to the gap, and the probe is constant-true today, so only a wedged event loop stops the pings), so ping cadence does not depend on `watch.interval_*` and a tracker outage, expired token or unreachable database, which turn `/api/health` `degraded` (503) but that a restart cannot fix, never restarts the server. The unit sets `WatchdogSignal=SIGTERM` so a hung server is stopped cleanly rather than aborted with a core dump.

Non-goal: a Prometheus or OpenTelemetry metrics endpoint. Health, `/api/scheduler/health` and the digest cover what operators of this single-process service need; add a metrics endpoint only if an external collector is actually deployed.

## Budget Limits

| Limit | Default | Config Key |
|-------|---------|------------|
| Per-run budget | $10.00 | `agent.max_budget` |
| Per-issue budget | $50.00 | `agent.max_issue_budget` |
| Max run wall clock | 14400s | `runaway.max_run_wall_clock_seconds` (0=disable, scaled by task complexity) |
| Max run steps | 100 | `runaway.max_run_steps` (0=disable) |
| Max LLM calls | 250 | `runaway.max_llm_calls` (0=disable) |
| Max step attempts | 80 | `runaway.max_step_attempts` (0=disable) |
| Max CI fix attempts | 2 | `ci.max_fix_attempts` (0=disable, at most 3) |
| Max address-review cycles | 3 | `pipeline.max_address_review_cycles` (0=unlimited) |

**`max_budget_usd` caps per attempt, not per call, when `agent.fallback_models` is
non-empty.** `_invoke_with_fallback()` in `sova/llm/client.py` passes the caller's
full `max_budget_usd` to every candidate in the chain rather than dividing it
up front, so a fast-failing primary does not starve a healthy fallback of
budget. A failed attempt reports no cost back to SOVA, so an exhausted budget
(`BillingError`) cannot repeat: it is not fallback-eligible and re-raises
before the next candidate runs. A fallback-eligible failure (rate limit,
timeout, provider unavailable, content filter) that occurs after the CLI subprocess has
already billed partial output within that attempt's own window is not
tracked, since the exception carries no cost data. The practical worst case
for spend across one call is therefore `chain_length x max_budget_usd`, not
`max_budget_usd`, when fallback models are configured. Operators who need a
hard aggregate ceiling should size `agent.max_budget` with this in mind rather
than assuming per-candidate deduction.
