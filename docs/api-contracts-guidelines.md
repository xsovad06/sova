# API Contracts Guidelines

API contract patterns, request/response models, and integration conventions used across SOVA.

## Dashboard API (FastAPI)

### Router Organization

33 router modules in `sova/dashboard/routers/`. Every `APIRouter` declares its resource stem as `prefix=` (`/work`,
`/settings`, ...; `test_every_router_declares_its_prefix` checks it), so a route's URL reads off its module. Two
modules carry a second router for a second stem: `auth.connections_router` (`/connections`) and `agents.ws_router`
(`/ws/agents`), and `setup` splits its `/setup` routes over two: `setup.router` (each route names its directory in the
request body) and `setup.project_router` (`/setup/commands/sync`, which acts on the request's own project).
Where they are mounted depends on the server mode (`sova/dashboard/app.py`):

- **Single-project**: `_register_api_routers()` mounts the project-scoped routers under `/api`; telemetry is at
  `/api/telemetry` and A2A at `/a2a`.
- **Multi-project (hub)**: the project-scoped routers exist only under `/p/{slug}/api`, and A2A only under
  `/p/{slug}/a2a`. There is no unprefixed `/api` copy, since with no project in the URL it would have to guess one.
  The global routers stay under `/api`: `fleet_manager`, `setup.router` (the wizard installs into a directory named
  in its body; `setup.project_router` is project-scoped, so a hub serves command sync only under `/p/{slug}/api`),
  `telemetry` (it picks the project from the payload's `project_slug` and answers 404 for a slug that names
  no registered project), and the `/api/projects` routes `app.py` declares itself.
- Every project-scoped route names its project with one dependency, `project_dir: ActiveProject`
  (`sova/dashboard/project.py`): the `/p/{slug}/` project on a hub (only the request's contextvar: never the startup
  project or the single-entry daemon registry, even when set), else the single-project server's startup project. It
  never falls back to the server's working directory. A route that must answer without a project (`GET
  /health/checks`, one failed `project` row; `GET /feed/briefing`, the empty briefing) takes `OptionalActiveProject`
  and handles `None`. A FastAPI auth dependency (`mcp._validate_mcp_auth`, the A2A cancel check) checks its header
  first and only then resolves the project, so a missing token is a 401 whatever the server's state. No router
  resolves a project itself (`get_project_dir`, `resolve_project_dir[_or_none]`, `get_default_project_dir`):
  `tests/test_dashboard_project.py` AST-scans every router module, allowing only the status socket, the hub-root
  A2A card, the canonical command catalog and the setup wizard's roots. Code outside a request (the status socket
  producer, run hooks) resolves through `sova.config.context.resolve_project_dir_or_none()`.
- A hub request whose `/p/{slug}/` names no registered project reaches `ProjectNotResolvedError` (from `ActiveProject`
  or from `get_session()`), which `create_app()` turns into a 404 `{"detail": "Unknown project"}`. Anywhere else (a
  single-project server started without a project) the same error is a 503 `{"detail": "No project is configured
  for this dashboard"}`, logged at warning, never the catch-all 500. A hub serves no project-scoped router at its
  root, so `/api/auth/status` or `/api/connections` there is a plain 404.
- A role card (`/a2a/{role}/agent.json`) names its project's A2A base as `url`: `a2a.endpoint_base` when set, else
  the request's base, with `/p/{slug}` appended on a hub. A hub's root `/.well-known/agent.json` has no project and
  serves the generic card, whose `url` is the server root; an A2A client of a hub discovers a project through its
  role cards.

| Router | Purpose |
|--------|---------|
| a2a | A2A protocol: Agent Card discovery and task management |
| agents | Multi-agent start, stop, status, output streaming, work items, and ranked next tasks |
| auth | LLM provider/agent runtime auth status and the Connections page |
| briefing | Dashboard page backing the awareness briefing |
| commands | The command catalog behind the Commands page: list, and one command by name |
| conversations | The feed panel's conversation tabs: open, send a turn, stop, read messages |
| costs | Cost tracking from the database |
| dependencies | DAG visualization, ranked ready tasks, and chain queries |
| dependency_health | Outdated, deprecated, and vulnerable dependency tracking |
| feed | SSE stream, history, activity narration, and briefing endpoints |
| fleet_insights | Cross-project analytics from FleetService |
| fleet_manager | Live fleet status and slot adjustment |
| handoff | Read, execute, and clear agent handoff actions |
| health | Read-only diagnostic checks for the settings page panel |
| issues | Change one tracker issue (its priority) |
| lifecycle | Issue lifecycle tracking and phase control |
| mcp | HTTP+SSE endpoint for agent self-inspection tools |
| models | Read-only LLM/runtime model enumeration |
| oversight | Status, runs, findings, run-now trigger, and finding actions |
| overview | Aggregated dashboard data; `/overview/stats?tz=` gives the Work header's 7-day success, merged-PR and spend figures; `merged` is `{status: "unavailable" or "unsupported", count: null, ...}` (every figure null) when GitHub could not be asked or the project has no repo |
| prs | PR tracker |
| queue | Priority-sorted issue queue |
| quota | CodeRabbit quota: rate-limit status and sync |
| reliability | Success rate, failure taxonomy, spend by outcome, and per-role monthly and per-step usage averages. A per-role row carries `paused_by_sova` and `stopped_by_user` (the former `incomplete` key is gone); `success_rate` is `done / (done + failures)` and null when no run counts toward it, and `insufficient_data` keys on those rated runs |
| resources | Resource monitoring data for agent runs |
| runs | Task run history from the database. `POST /runs/{run_id}/mark-failed` is a 308 to `/work/{run_id}/mark-failed` under the same prefix (308, not the 301 #1211 named, since a client may resend a 301'd POST as a GET and drop the body). The Work route answers a run already terminal with 200 and an `error` key, where the old route answered 409 |
| settings | Config (grouped with default, stored and environment flags), reset to default, invariants, detected stack, installation status |
| setup | Project onboarding, scanning, and installation |
| spec | Read, approve, revise, skip, reject specs |
| supervisor | Status, manual poll trigger, decision log queries, approval plan, and persona |
| tasks | Open issues from the task source |
| telemetry | Receives run summaries from remote SOVA instances |
| work | Unified active tasks, run history, the Work board, and hidden issues |

### Version Policy

The dashboard API is unversioned: there is no `/v1` segment, and the dashboard's own pages are its only supported
client (plus the machine endpoints: telemetry, A2A and MCP). A change keeps old clients working where that is cheap
and announces itself where it is not:

- Adding a route, an optional request field or a response key needs nothing.
- Moving a route leaves a redirect at the old path for a release (308 for a non-GET, so the method survives), as
  `/runs/{run_id}/mark-failed` does; removing one or renaming a response key updates every caller in the same PR.
- A versioned prefix becomes worth adding when a client outside this repository depends on a route's shape and
  cannot move with it. That client then gets `/api/v1`, and the unversioned routes stay the dashboard's own.

### Response Format

Flat dicts with resource-centric keys, no global envelope:

```python
# Collections
return {"roles": [...], "builtin": [...]}
return {"queue": items, "total": len(items)}

# Action confirmations
return {"status": "ok", "slug": slug}
return {"status": "deleted", "name": name}

# Composite
return {"has_handoff": True, "handoff": data, "handoffs": [data]}
```

### Response Schemas

Every new route declares a named response schema. The service that builds the payload declares a `TypedDict`
(`...Response` for the top level, `NotRequired[...]` for a key only some branches send) next to the function that
returns it, or keeps the dataclass or Pydantic model it already has; the route returns that type (`-> XResponse`),
or names it in `response_model=` when another branch returns a `Response`. FastAPI publishes it in
`app.openapi()["components"]["schemas"]`. The router imports the type from the service, never the reverse, and
class names stay unique so the component names stay unqualified.

A response model documents the existing wire format; it never reshapes it. FastAPI drops every key a `TypedDict`
does not declare, at any depth, so a schema lists every key any branch sends, and a nested part that is open-ended
stays `dict[str, Any]`. A row that carries many fields but has a few a page reads declares those few and passes the
rest through with `@with_config(ConfigDict(extra="allow"))` (`OpenPR` in `sova/work/pr_state.py`). A declared
field's type must match what every branch sends, `None` included: pydantic rejects `None` for a plain `str` or
`int`, which turns the poll into a 500. `tests/test_dashboard_agents_modules.py` round-trips each Agents page route's
payload, built by the real service with fakes for GitHub and the CLI, through its schema to prove no key is lost,
degraded branches included (a logged-out or unbuildable provider, an unavailable runtime). The same file derives
the endpoints the Agents page modules fetch from their `apiUrl()` calls and fails when one is missing from its
typed-route list, so a newly consumed endpoint cannot stay untyped.

`tests/test_dashboard_response_models.py` pins the number of routes still answering without a named schema: a
response model that is a mapping in any form (`dict`, `dict[str, Any]`, `Mapping[...]`), a list of mappings, a
shapeless model (a bare `list`, `Any` or `object`), or no response model at all on an API route (`response_model=None`, a raw `JSONResponse`, no annotation); a route
returning a page, a redirect or a stream is exempt. The number only goes down: a PR that types a route lowers it in
the same change, and a new untyped route fails the test. #1385 counted 156 bare-`dict` routes, the first walk found
158 (two landed in between), typing the Agents page routes took that to 143, counting the other forms as well
gave 185, and typing `GET /api/agents/next-tasks` (`NextTasksResponse`) gives the current 184.

### List Limits

A list endpoint a page polls takes `limit` and `since` as optional query parameters, so existing callers keep
working, and the list stays a list (no envelope, cursor or `total` count is added; only `GET /api/queue`,
`GET /api/agents/active` and `GET /api/lifecycle/active` add a `truncated` flag). `limit` defaults to
`LIST_LIMIT_DEFAULT` (100), or `PANEL_LIMIT_DEFAULT` (5) on a compact panel (`GET /api/agents/next-tasks`,
`GET /api/agents/interrupted`), and is declared `Query(ge=1, le=LIST_LIMIT_MAX)` (500), all from
`sova/db/limits.py`, so no client can ask for an unbounded page. `since` is an ISO 8601 timestamp, an inclusive lower bound on the
timestamp the view already sorts by (a naive one is UTC), applied before the limit: `GET /api/lifecycle/active`
(`updated_at`, newest first), `GET /api/queue` (the issue's `created_at`, the queue keeping its priority order, an
issue with no creation time left out), `GET /api/agents/active` (`started_at`, newest first) and
`GET /api/agents/interrupted` (`ended_at`, within the banner's 24 hour window). The timestamp differs per
endpoint, so `since` is not one incremental-polling cursor: on `GET /api/queue` it is the issue's tracker creation
time, so `?since=<last poll>` returns only issues created since then and drops every older issue still queued (a
client wanting the whole queue sends no `since`), while on the run endpoints it is the run's own start, end or
update time.
`GET /api/work/history` already took both. `GET /api/work/active` and `GET /api/work/issue/{n}` take neither but
read at most `LIST_LIMIT_DEFAULT` runs, newest first (the run detail page's issue history shows at most 100 runs);
no page script reads `GET /api/work/active` or `GET /api/lifecycle/active`. Those two routes pass the page size
explicitly too, though `get_active_work()` and `get_runs_for_issue()` default to `LIST_LIMIT_DEFAULT` themselves
(capped at `LIST_LIMIT_MAX`): a reader that needs every active run (the Work board, `GET /api/work/active-grouped`)
opts out with `limit=None`. `GET /api/lifecycle/active` reads one row past the page to set an exact `truncated`.
The queue applies them after each issue's runs are reduced to the latest (in the query, binding the queue's issues
in chunks of 400 to stay under SQLite's bound-variable cap), so a limit never drops an issue's newest run, and the
Queue page, which filters and counts the queue client-side, asks for `limit=500`. Its response carries `truncated`
(the limit left matching issues out), and the page then says it shows only the first issues loaded. `GET /api/agents/active`'s `limit` counts only live CLI-spawned runs (read in pages of at least
`LIST_LIMIT_DEFAULT` rows, following a `(started_at, id)` keyset rather than an offset, until one live run past the
limit is found or none remain, so a dead pid the sweep has not repaired yet hides no older live run, a run turning
terminal between pages cannot shift one out of the scan, and a small limit costs no query per dead row), never the dashboard's own pool;
its `truncated` says the limit left live runs out, and the Work page's log tab strip then says more agents are
running than it shows.
`GET /api/work/summary`'s `active` is a count query, never the length of the bounded active list. The liveness sweep and the recovery selects are not list
views: they must see every active run and take no limit.

### System Metrics Agent Rows

`GET /api/resources/system/metrics` returns `get_system_metrics()`'s dict with each `agents` row (`{run_id, issue, role, pipeline_variant, cpu_percent, memory_rss_bytes}`, the request project's own pool) carrying `pipeline_variant`, a string or `null`: `resource_service.with_agent_variants()` fills it on a copy of the cached dict from `work_service.get_run_variants()`, the same resolution as the Work board's running entries, and leaves it `null` for a row without a run id, a run with no TaskRun row or a failed lookup, so the popup's badge falls back to the stored role's base action (`formatRole()`, `roleColor()`).

### System Memory Pressure Fields

`GET /api/resources/system/metrics` answers four memory-state fields under `system`. `memory_pressure` (`ok`, `warning`, `critical`) is the memory guard's verdict and `memory_pressure_reason` its cause: `none`, `low_available`, `system_pressure` or `both`; both read `ok`/`none` while `memory_guard.enabled` is false. `kernel_pressure` (`normal`, `warning`, `critical`, `unknown`) is macOS's own level and `swap_used_bytes` the swap in use; they are reported whatever the guard says. `unknown` (any other system, or a failed read) hides the popup's Pressure row, and a `null` swap its Swap row; `0` is a reading. Every reading fails on its own: with memory unreadable, `memory_total_bytes`, `memory_used_bytes`, `memory_percent` and `memory_available_gb` are `null` while the verdict and `kernel_pressure` are still reported, and an unreadable `cpu_percent` is `null` too. The payload is `{"available": false}` alone only when neither CPU, memory nor the kernel level could be read. A client shows the cause from `memory_pressure_reason` and never works it out from the numbers. An `error` with code `memory_pressure` from a refused start carries the same `reason`, and its `available_gb` is `null` when available memory could not be read.

### Nullable Live CPU Reading

The live `cpu_percent` of an agent (`/api/resources/{run_id}/live`, the `agents` entries of `/api/resources/system`, and the agents listing) is `null` until its collector has a second sample: the first one has no CPU baseline, and `0.0` would be a reading never taken. The unit is psutil's: 100 is one full core and a multi-core process tree exceeds it, so no consumer clamps it to 100. Every consumer treats `null` as "no reading yet": the client renders a placeholder (`CPU —`, or `--` through the shared `formatCpuCores()` in `static/js/core/format.js`), and the run chart leaves a gap at a null sample. The client shows an agent's reading as cores busy (`formatCpuCores()`: 250 is `2.5 cores`) and plots the run chart in cores, because the system-wide `cpu_percent` of `/api/resources/system` is a share of the whole machine (100 is every core busy, shown by `formatCpuPercent()`) and the two side by side as percents read as a contradiction.

Stored readings use NULL the same way (migration 042 made `resource_samples.cpu_percent` and `resource_summaries.peak_cpu_percent`/`avg_cpu_percent` nullable). `/api/resources/{run_id}/samples` serves a `null` `cpu_percent` for the first sample, which is stored with its valid memory, I/O and thread data. A summary of a run that ended before its second sample keeps its true `sample_count` and its real memory and thread peaks, with `peak_cpu_percent`/`avg_cpu_percent` `null` (`/api/resources/{run_id}/summary`, a run's `peak_cpu_percent`, shown as `--` on the run page); `sample_count` is never a flag for "no CPU reading". A run with no sample at all (sampling failed or the process ended first) stores no summary, so `/summary` answers `"summary": null` and the run page shows no resource card instead of zeros. The capacity recommendation reads only summaries whose CPU columns are non-null.

Fleet totals (`_aggregate_totals()`) sum only the numeric readings and say how partial the sum is: `agents_with_cpu_reading` of `agents_running`. `total_agent_cpu_percent` is `null` when agents run but none has a reading yet (and `0.0` only when no agent runs), which the capacity recommendation reads as no load from other projects.

CPU is measured from the CPU-time deltas of processes alive across two samples, so a short-lived descendant that starts and exits inside one sampling interval (ruff, git, a quick pytest worker) never contributes: the reading undercounts a tool-heavy agent. A new consumer of `ResourceSample.cpu_percent` must handle `None`; `tests/test_resource_dashboard.py::TestNoCpuReadingYet` and `TestCpuRenderingInTheClient` cover each current one.

### State Display Fields

Any payload that carries a `state` string for the UI also carries `state_label` and `state_color`, both produced by `state_label()`/`state_color()` in `sova/work/state.py` (work items and their `pr_details`, open PRs, queue items, `/api/tasks/issues`, dependency-graph nodes, and `pr_state_label`/`pr_state_color` for a node's PR). A PR's label and color are always built from the same raw computed state, never one from the collapsed graph `pr_state`, so the two cannot name different states. `state_color` is a token (`gray`, `gray-dim`, `yellow`, `peach`, `green`, `green-strong`, `purple`, `blue`, `red`, `lavender`), never CSS or a hex: `static/js/core/colors.js` maps a token to badge classes (`stateBadgeClasses`) or a hex (`stateHex`). A state the module does not know comes back humanized and `gray` rather than blank, so register a new state there instead of adding a per-page table. `stateHex` gives each token that needs its own fill a distinct hex (`green-strong` reads `--ctp-green-strong`, a deeper shade than `green`), so a graph node still in review and a finished one, or an Approved PR and a Ready to Merge one, never share a dot; only `gray-dim` is drawn as plain `gray` on a canvas, where it differs from `gray` by badge text shade alone. A client that caches a render keyed on a node's fields must key on `state_color`, `pr_state_label` and `pr_state_color` as well as `pr_state`, which is the collapsed value (`supervisor.html`'s `_computeGraphKey()`).

### Next Tasks and Work Item Suitability

`rank_next_tasks()` (`sova/supervisor/suitability.py`) is the one pure, LLM-free function that orders the issues an agent should pick up next. Two endpoints read it, both through `work_item_service.py` (`rank_graph_entries()` and `ranked_task_payload()`), so they cannot disagree on order or entry shape:

- `GET /api/agents/next-tasks?limit=5` (`limit` 1 to `LIST_LIMIT_MAX`, default `PANEL_LIMIT_DEFAULT`) returns `{tasks, unclassified_count}`.
- `GET /api/dependencies/ready[?milestone=]` returns `{ready}`, unbounded. **Breaking change**: it used to list every `autonomous` or `unclassified` issue in any non-excluded state in id order. It now lists only `autonomous` issues in `triaged` or `researched` state with no running agent and no open PR, ranked. Nothing in-repo outside tests read the old shape. With `?milestone=X` (a number or a title, as `gh issue list --milestone` takes it) the list holds only the issues that fetch returned, which the graph records as `requested_issues`; the endpoint never compares `X` with an issue's `milestone` string, so a number or a differently-cased title cannot turn the list empty. The filtered graph also carries the out-of-milestone dependencies it fetched individually (so blockers classify), and those are never offered. `unblocks` then counts dependents inside that milestone's subgraph, so it can be lower than the same issue's count from `next-tasks`, which ranks over the full graph.

Both share one entry shape: `id`, `title`, `state`, `state_label`, `state_color`, `milestone`, `url`, `priority` (the level), `mode`, `rank` (1-based position in the full ordering, even when `limit` truncates), `why`. Order is priority rank (`Priority.rank`, no local table), then most transitive dependents unblocked, then milestone phase (`sova/adapters/milestone.py`, `Phase 0` before `Phase 1`, no milestone last), then issue number, so the order is total and independent of input order. `why` is an ordered token list: `priority:<level>` always, `unblocks:<n>` only when n is above 0, `phase:<n>` only when the milestone parses, `state:<state>` always. Unblock counting skips `DONE` and epic dependents and does not walk through them, and is cycle-safe.

`unclassified_count` covers exactly the unclassified issues in the ranker's own pool: `triaged` or `researched`, no running agent, no open PR. Each one joins `tasks` once it gains `agent:ready`. Backlog and needs-spec issues are not counted; a count for those would be a separate field.

**Local assessment records are not read.** An issue with only a `sova assess set` or `/find-task` record and no `agent:ready` label classifies `unclassified`, matching its graph node. If local records are ever supported, the graph node and the ranker must change together, both checking `local_assessment_applies()`.

A graph failure is an error, never an empty list: `next-tasks` and `ready` return 503 for a config or adapter failure and 500 otherwise, because an empty list means "nothing to do". Both endpoints take their running-agent and open-PR exclusions from one helper, `next_task_exclusions(project_dir)` in `work_item_service.py`, called with the explicit project directory, so only the shared ranker decides what they return. Its lookups fail open on any exception (state-only filtering, logged), parse an agent's issue whether it is stored as `507` or `#507`, and an open PR excludes every issue it links to (`linked_issues`), not only its primary one. An empty pool is 200 with `tasks: []` and `unclassified_count: 0`.

Every task entry in `GET /api/agents/work-items` carries `suitability: {mode, reasons, blocked_by}`, classified by `assess_suitability()` from the cached dependency graph's own `Task` for that issue, so it matches the graph node by construction. `mode` reflects labels and dependencies only and ignores task state. An issue the classifier cannot resolve dependencies for classifies `blocked`, never `autonomous`, and the reason says why: `assess_suitability()` reports every such case as `{"source": "graph", "value": "unavailable"}`, and the work-items endpoint (`_classify_queue_item()`, the only place that knows whether a graph exists) refines one of them to `{"source": "graph", "value": "missing"}`: a graph was built but lacks the issue (one created since it was cached, or a closed issue outside the closed-issue window). `unavailable` therefore means there is no graph (it failed to load, was never built, or is in its failure backoff) or the id does not parse as an issue number, so a reader can tell a tracker outage from a gap. A label reason (epic, human-only, on-hold) is never replaced. Every open issue the tracker lists is a node of a freshly built graph, however old: the build lists the 500 most recent issues (open and closed) and then always lists every open issue on its own, paginated, merging in the ones the window left out, so a ready issue older than the window is still ranked. The second listing is not conditional on a full window because the adapter, not the build, decides how many issues a listing returns (Jira's unpaginated listing returns at most 50 whatever limit is asked for), so a short window is no proof it is whole. The build fails if either listing fails or an empty open listing contradicts an open issue in the window. Jira reports a failed page or a repeated cursor as a listing error. Label-driven modes (epic, human, on-hold) still take precedence. Standalone PR items have no issue to classify, so their `suitability` is `null`. Every entry also carries `lane` (`autonomous`, `interactive`, `human` or `null`) and `lane_label` (`SOVA work`, `Interactive`, `Human only` or `null`), and so do each node of `GET /api/dependencies/graph` and each board, chain and search entry. `issue_lane()` (`sova/supervisor/suitability.py`) derives it from the same `Task` with dependencies left out, so an issue whose `mode` is `blocked` by a dependency keeps its lane; an epic and a closed issue never have one; otherwise the `human_only` state is the `human` lane, even without the label and even when on hold (a Jira status can map to it), and any other `agent:on-hold` or unlabeled issue has none. A work item also carries that dependency-free classification itself as `label_suitability` (the shape of `suitability`, `null` where that is), which the board places and explains an issue by. A lane is for placement and display: whether an agent may start the issue is still `mode`. The graph load behind `work-items` never waits while a previous graph exists: the response classifies from the previous build's graph (kept per project, keyed by its resolved directory, until `forget_graph()` drops it, whatever its age; a failed rebuild keeps it and the response's `graph` field, `{graph_age_seconds, graph_refresh_failed}`, says how old it is, the age counted from when the graph was fetched) and the rebuild runs in the background, so the cache expiring or an agent spawn invalidating it neither stalls the request nor flips every task card to `blocked`. With no previous graph the poll waits at most 3 seconds, concurrent polls share one build per project, and a slower build keeps running and warms the 180s graph cache; only a project that has never built a graph (or whose graph `forget_graph()` just dropped) classifies `blocked` with the `unavailable` reason. A build is capped at 120 seconds (a build that hits the cap is logged as `work_items.graph_failed`, not as the routine `work_items.graph_timeout` of a poll's own 3 second wait running out), and a failed build is not retried for 30 seconds so a tracker outage does not repeat the full issue fetch on every poll. The poll costs tracker calls: the server rebuilds the work items about once a minute while a tab has a socket open (the Agents page no longer polls `work-items` itself), and that rebuild starts a graph build whenever the cache has expired, so an open page adds one build per 180 seconds per project (about 20 an hour, plus one after each agent spawn or epic close), each a 500-issue listing, the open-issue listing, and one `gh issue view` per dependency outside the listing. The shared build and the cache bound this to one build per project whichever consumers ask, but the budget is the tracker's own API rate limit, shared with every agent. `next-tasks`, `ready` (without `?milestone=`), `GET /api/work/board` and `GET /api/work/search` read the graph through `load_ranking_graph()`, which likewise answers from the previous graph at once while the shared rebuild runs (#1459: a board request otherwise took up to 21 seconds each time the cache expired), and with none awaits that same shared build, so a cold-cache work-items poll and a ranking request run one fetch between them (the board passes the resolved project path and the others the request's value, but every graph map is keyed by the resolved path). A rebuild that changes the graph sends `work_items_changed`, so an open board reloads onto it. A cold call has no wait limit of its own beyond the 120 second build cap, and within the 30 second backoff they raise a new error chained to the recorded failure (`GraphConfigError` stays a `GraphConfigError`, so it remains a 503; anything else becomes a `RuntimeError`, a 500) instead of fetching again, since they must fail loudly rather than degrade. The error is new on every call because re-raising the one stored exception would add each request's frames to its shared traceback. At shutdown the lifespan calls `cancel_graph_builds()`, so a build stuck in a tracker call does not outlive it. A `?milestone=` graph is a rare manual build that bypasses the graph cache, so it is built on its own.

### Work Board

`GET /api/work/board[?milestone=&owner=all|mine]` returns `{stages, columns, agents, api_health, github_user, jira_display_name, milestones, people, label_choices, up_next, more_ready, queued, queue_order, running, other_runs, review, needs, interactive, human, unsorted, blocked, done_today, chains, other_blocked, hidden, unavailable}` from `work_board_service.build_board()`. `columns` lists every stage in board order as `{stage, label, color, description, entries, column, group}`: `entries` names the payload key holding the stage's entries, `column` the stage whose column shows them (`review`, `interactive`, `human` and `unsorted` show in `needs`, `blocked` in none, and `unsorted` in none while the view has no card for it) and `group` how a stage inside another stage's column is drawn there (`section`, for `review` and `interactive`: open, under the column's own cards, and a stage of its own on a phone; `collapsed`, for `human` and `unsorted`; `null` for a stage with its own column), so the board is five columns. `agents` is `{running, limit}` (the pool count a start is checked against), `milestones` the milestones of the issues ranked for Up next, `people` everyone assigned to an issue of the project whatever the filters (the assignee picker's choices), and `label_choices` the labels the label field offers, as strings sorted ignoring case: those SOVA owns plus those an open issue carries, never `priority:` ones (a Jira project is not offered a name with a space). Every entry also carries `depends_on` and `dependents` (open, non-epic issue numbers), `milestone` and `decisions`; `decisions`, which an `other_runs` entry and a `chains` issue carry too, lists the open questions whose prompt file (`.claude/agent-control/decisions/*.md` in the primary checkout, written by `/decisions`) names the entry's issue or PR in `ref`, ordered by file name, each `{file, question, checked, copy, open_in}` (`question` at most 300 characters, `checked` at most 60, `copy` the exact line that starts a session from the file, `open_in` the project's path in the primary checkout when the dashboard's project is in a linked worktree, where that line would not find the file, else `""`); it is `[]` for none and `null` when the folder could not be read, which `unavailable` names as `decisions`; work-item entries add `mode`, `assignees` (the issue's own, never its PR's; `null` when they are not known), `jira_key`, `labels` (the issue's, without the `priority:` ones; `null` when they are not known), `created_at` (when the issue was opened, or `null`), `pr` (`{number, url, state, state_label, state_color, ci_state, mergeable, merge_state, is_draft, threads_resolved, threads_total, additions, deletions, changed_files, author, assignees}` or `null`), `last_run` (`{run_id, role, status, ended_at}` or `null`) and `actions` (the work item's primary and secondary actions for its state, primary first, each `{id, label, style, handler, handler_args}` plus `merge_blockers` on an Integrate action and `confirm` (`{title, message, confirm_text}`, asked before it runs) on Address PR for a `decision` entry, limited to the handlers the page runs: `start_agent`, `run_command`, `trigger_rebase`). Every issue is in exactly one column; each entry carries `number, title, url, stage, state, state_label, state_color, priority, start` (`number` is `null` for a PR with no issue), and the client keeps no stage table. `start` is `sova.work.state.start_action()`: the `start_agent` action the issue's state calls for (Triage on backlog, Research on triaged, Develop on researched, Resume on in_progress), or `null` for a state with a PR, a parked, human-only or done state; Start, Start now and a failed run's card run it, so a triaged issue gets the researcher, not a developer its Gate 3 would refuse. An entry whose issue is `blocked`, `interactive`, `human` or `epic` carries no first-start researcher or developer launch in `start` or `actions` (`withholds_launch()`, the dependency graph's own rule; triage and PR actions stay, except that an entry in the interactive lane carries no triage either). `up_next` holds at most 5 entries (the unchanged `rank_graph_entries()` order, filtered to issues whose stage is `next`, not hidden, and assigned to the configured owner when `owner=mine`) with `rank`, `milestone`, `unblocks` and `why`; `more_ready` counts the ready issues beyond them and is never negative. `milestone` limits the ranking only. `running` adds `run_id, role, pipeline_variant, step_name, step_index, total_steps, ci_state, elapsed_seconds, cost_usd`; `other_runs` lists the running runs no `running` entry shows (a planner run, or one on an issue the work items leave out) as `{run_id, issue_number, pr_number, role, pipeline_variant, run_label, step_name, elapsed_seconds, started_at}`, oldest first, so each still has a View log and Stop when supported; `review` adds `pr_number, ci_state, threads_resolved, threads_total`; `needs` adds `kind` (`merge`, `review_budget`, `decision`, `spec`, `stale_label`, `failed_run`), `reason`, `pr_number` and the latest run's `run_id` and `role`, a `decision` entry (state `pr_needs_decision`) adds `waiting_findings` (what the PR's last address cycle left for the user, each `{finding, question, url}` as plain text to escape, `question` `""` when the agent gave none, `url` the finding's thread or comment on GitHub, or the PR itself when nothing there shows it), a `failed_run` entry adds `retry_allowed` (whether the issue's state passes the failed role's own gate, `allowed_input_states`; a developer or reviewer run on a PR passes in any state, and a run whose role is not a built-in one, such as a slash command's, is never retried as an agent), without which its card shows no Retry, and a `spec` entry adds `approve_allowed` (false for a mode that withholds the developer launch, so the card shows no Approve and start) and `spec`: `{complexity, complexity_source, open_questions, unanswered, develop_model}`, what Approve and start leads to (`complexity` is the issue's tier as the developer's AssessStep will read it, from `sova.core.issue_tier.resolve_issue_tier()`, and `complexity_source` is `spec`, `research` or `heuristic`, `open_questions` and `unanswered` count the spec's Open Questions, a blank answer counting as none, `develop_model` is `{model, runs_as, source, why}` from `model_map_service.develop_model_for()`, the Models view's develop row narrowed to that size, `source` one of `size`, `route`, `role`, `pin`, `runtime`); a fact that could not be read is `null`, never 0, and fails alone (the size and model, or the question counts, of that card only), an unloadable config nulls only `develop_model`, and any such failure names `spec_facts` in `unavailable` (a spec with no file or an issue the graph lacks is not a failure); `interactive`, `human` and `unsorted` add `reason` and `reason_source` (the label or record the classifier reported with dependencies left out, or `human_only` from `state`), `interactive` and `unsorted` add `blocked_by` (the open issues its work waits for, empty for none) plus `external_blockers` (`owner/repo#N` references, present only when another repository's open issue blocks it), and an entry whose `lane` is `interactive` and that has no PR, in any column, carries no `start`, an empty `actions`, and `retry_allowed` and `approve_allowed` `false` where it has them, since its question is settled in a conversation (`blocked` in `mode` or not); with a PR it keeps the actions of its PR's state, without any first start (its `retry_allowed` and `approve_allowed` stay `false`); `blocked` adds `blocked_by`; `done_today` entries (one per issue a PR merged since server-local midnight finished, plus one number-less entry per PR whose merge left its issue open, newest first) add `pr_number` and `merged_at`. `chains` lists only the dependency chains (two or more open, non-epic issues, dependencies first) containing an issue on the board, and `other_blocked` counts open issues still waiting on a dependency that are neither on the board nor in a listed chain. A graph failure is a 503 (config) or 500, never an empty board; the sources that only enrich it fail open and `unavailable` names them (`done_today`, `open_prs` when the open-PR lookup failed, so a PR that links an issue second cannot keep it out of Done, `active_runs` when the run lookup failed, so `running` entries lack step, progress and cost details, and `queue_prune` when removing closed issues from the saved queue failed, so the board hides them but the stored queue still holds them). `queue_order` is the whole saved queue (closed issues pruned) as issue numbers, so a card's Move up and Move down read its place in the order a move acts on, including a queued issue another column shows. A queued issue is never offered in `up_next`, even when the work items lack it, and takes the stage `work_stage()` gives its graph state (a queued issue the graph shows in progress is in `running`, not `queued`). An issue two PRs merged today link appears once in `done_today`, with the most recent merge, and an issue in `done_today` is in no other column, since `done` is the first stage that applies and the cached work items can lag a merge. That holds only when a merged PR finished the issue: an issue the graph still lists as open (on_qa counts as finished, and so does an issue a PR closes, or whose own work-item PR merges, within `GRAPH_CACHE_TTL` plus a 60 second margin for the graph build (about 240 seconds) of the merge, since the graph lags that close; after that window the graph is trusted, so a reopened issue keeps its own column, and an issue the graph shows closed is done even when an open PR links it second), or that an open PR other than the merged ones links (a "Part of" phase PR; an open PR counts for every issue it links, not only its first), keeps its own column, and so does an issue the graph lacks whose work item is still open. Each of its merged PRs shows in `done_today` as its own entry with `number` `null`, the PR link as `url` and no `jira_key`, once per PR even when the PR links several such issues, and not at all when the same PR also finished another issue it links (that issue's numbered entry shows the merge).

With `owner=mine`, Up next filters before the five-card limit; each entry's `mine` flag is computed by the server and used by the client for other columns and dependency chains. Issue assignees match the configured identity for their tracker; PR authors and assignees match the GitHub user. GitHub PR authors and assignees appear as avatars, while Jira assignees appear by display name. Active tracked runs, including rebases, put an issue with an open PR in Running before PR review state is considered. A follow-up run suppresses the Done today card of an issue a merge finished; a merge on an issue that is still open shows as a number-less entry even while a run owns the issue. In review includes open PRs awaiting CI or review, draft or conflicted PRs, changes requested, and tracker issues labeled in review; it does not imply an unresolved review thread. On a Jira board, open and merged PRs must link a full key from the configured project; a numeric suffix from another Jira project cannot create a card or exclude an Up next issue. Jira linked PR cards use the tracker issue title and URL when the graph has the issue. The Mine filter keeps the prior board hidden while an owner change loads, including when the refresh fails.

`GET /api/work/search?q=` returns `{results, more}`: the open issues matching `q`, on the board or not, from the dependency graph the board reads (no tracker call of its own). On Jira boards the open-issue listing reads up to 2,000 tickets that match the board's filters. Boards sharing a Jira project key cache separate graphs for each site, credential, component, JQL filter and field mapping. A full Jira key matches its issue first, ignoring case. A number (`1418` or `#1418`) matches that issue first, then the issues whose number starts with it; words match the titles holding every one, ignoring case; newest first within each, at most 20 (`more` counts the rest). Each result is a board entry without `stage` (the state alone cannot place an issue the way the board does, so the board's columns are the authority; `start` is included, and `actions` holds it, with the board's launches withheld; an epic, human or interactive-lane issue has neither) plus `mode`, `assignees`, `jira_key`, `depends_on`, `dependents`, `milestone`, `labels` (without the `priority:` ones) and `decisions`, so the drawer can open an issue the board does not show. `q` is at most 200 characters (a longer one is a 422). A missing or empty `q` returns no results without reading the graph; a graph failure is a 503 (config) or 500, never an empty list.

`POST /api/agents/start` with `role: "developer"` (or no role, checked only when `dispatch()` would route the issue to the developer: BACKLOG, TRIAGED and IN_REVIEW still start triage, the researcher and the reviewer), no PR and no `force` reads the issue first and refuses one whose state `DeveloperRole` would refuse (`check_developer_state()`) with a 409 whose `detail` is `{code: "state_not_ready", message, state, next_role}`, `next_role` being the role `role_for_state()` gives the state (`researcher` for triaged) or `null`. An unreadable issue fails open to the role's own gate.

`POST /api/agents/start` (and so `sova_start_run`) refuses a role that is not a built-in one, after nickname resolution, with a 400 whose `detail` is `Unknown role '<name>'. Valid roles: ...` plus a note that a command such as address-pr is not a role, before any run row or agent is created (`unknown_role_refusal()`, `sova/runs/validation.py`, code `unknown_role`). A resume whose stored role is not a built-in one (a command run, or a role SOVA no longer has) is refused the same way. `outcome_unverified` is a boolean on every run in a run list (`GET /api/agents/interrupted` and the other `_run_to_dict()` lists), true only on a run whose outcome could not be verified.

`POST /api/agents/start` (a reviewer, or a developer with a PR) and `POST /api/agents/command` (`address-pr`) move a human-only or needs-spec issue to in review when its open PR links it, and then answer with `notice` ("Removed human-only from #N"); a start that removed nothing has no such notice. A move answers the `suitability_blocked` refusal the human-only label would otherwise give a developer with a PR, never one from a local `sova assess` record. On a human-only epic both refuse with a 409 naming the epic (code `human_only_epic` in the start result), as does a developer start without a PR, and `override_suitability` does not bypass it. The launch refusal needs the issue to be read: an unreadable one is left to the role's gate (full entry: docs/architecture-deep-dive.md, "no failed run undoes a protected state").

`GET /api/queue/untriaged` returns `{untriaged}`: the queue's issues whose state is `backlog`, as `{issue, title}` in queue order, or `null` when the tracker could not be read (no config, a GitHub source with no repository, an adapter failure or an empty read under a rate limit: the queue service returns that failure with the tasks, `_TaskRead.failed`, rather than keeping it in module state). It reads only the cached adapter list, not the run history, PR and spec lookups `GET /api/queue` adds, so the Work page's Triage all refreshes its count with the side figures cheaply. A triage or harden batch drops that cached list as it ends, before its status reads as done, so the page's re-read after the batch never offers the issues it just triaged again. Triage all reads it (the page never names a tracker state) and starts `POST /api/queue/batch` with `action: "triage"` for the confirmed issues still listed. `GET /api/queue[?limit=&since=]` returns `{queue, truncated}`, the priority-sorted issue list (`issue`, `title`, `state`, `state_label`, `state_color`, `action`, `labels`, `url`, `last_run`, ...), at most `limit` (default 100) issues (see "List Limits").

`PUT /api/supervisor/queue` takes `{issue_numbers, based_on?}`. Without `based_on` it replaces the stored queue outright. With `based_on` (the queue the new order was computed from, as the Work board's Move up and Move down send it) the write is rebased onto the stored queue, so a concurrent add or removal is kept, and the response carries the queue as saved.

`GET /api/feed/activity?tz=<IANA zone>` is the activity feed panel's whole view, built per request for the request's project (never read from a contextvar in a deferred task): `{generated_at, tz, today, attention, background, background_summary, periods, empty_today_text, labels}`. `today` entries (one per issue, else PR, else lone run, newest first) carry `key`, `issue_number`, `pr_number`, `title` (null when the tracker lookup failed), `text`, `state`, `state_label`, `state_color`, `running`, `started_at`, `cost_usd` (today's runs of that group, null while a run is going) and `number` (what the Work history's `?number=` filter takes); a group in `attention` (whatever the kind, including a spent review budget or a watchdog kill) keeps a `today` line only for a finished run that is not a research, review or address-review run earlier today, and that line never mentions what needs the user. `state` of a run going is `agent_running` (`sova.work.state`); a kept line of another kind has `state` `finished` and a past-tense `text` ("Opened PR #N."). Each action a user confirmed from a feed conversation today is its own `today` line too: `key` `event:<feed event id>`, `text` the event's title ("Done from a conversation: ...", or "Failed from a conversation: ..." with the reason for an action that failed while executing), `state` `finished` (`failed` for a failed one), `issue_number` the action's `issue` param when it has one, and `cost_usd` null. `attention` is not limited to today: a failed, awaiting-approval or watchdog-killed group stays until a newer run settles it, looking back 14 days (the one explicit expiry), so it does not vanish at midnight. A run row left non-terminal for over 12 hours is not counted as running. Its items add `identity` (`kind:key:token`, the token naming the failing, killed or newest run, else the PR, so a second failure on an issue is a new identity; the client's unread set stores it, per project), `kind` (`failed`, `needs_approval`, `review_exhausted`, `needs_decision`, `watchdog_kill`), `color` and `action` (`{id, label, ref, confirm, confirm_text, started_text, failed_text}` for `POST /handoff/execute`, the three texts being the confirm question, the result and the failure wording, so the client words nothing, or null when no handoff answers it, in which case the client links to the issue's Work board card, `/work?card=N` or `card=pr:N`, which selects it and opens its details (a card not on the board narrows the Work run history to the item instead); `ref` is the issue, or `pr:N` for a PR with no issue and for an issue-keyed item whose only handoff was started from its PR (the PR number may be stored as text), which `POST /handoff/execute` reads as the PR in its `issue` field: it matches the handoff carrying PR N (an issue-backed one too), and a `pr:` ref whose number is not a plain integer is a 404). A review budget that ran out, and findings left for the user to decide, come from the work-items snapshot, and the items last seen stand while the snapshot is absent. `background_summary` and `labels` (`attention`, `today`, `earlier`, `open_in_work`, `no_activity`, `load_failed`, `badge`, `badge_unread` with a `{count}` slot) are the panel's fixed wording (`base.html` renders `load_failed` and the badge labels onto the page too, since a failed first load has no payload), from `feed_narration.py`, so the client writes none. `background` is `[{kind, count, text}]` (run-less events only: `agent` and `handoff` events narrate a run, a `conversation` event is its own `today` line, a batch counts once when it finishes), `periods` is `[{key, label, text, starts_at, from, to}]` with `from` and `to` the period's local dates, both inclusive, which the Work history takes as `?from=&to=` (its custom range); a period's `label` and text are worded in `feed_narration.py` (fixed English month names, never the server locale), and the text counts the issues worked on (else PRs, else lone runs), the merges, the failed runs and the cost. Every `text` is a sentence from `feed_narration.py`; the payload carries colour tokens from `sova.work.state`, never a colour. `tz` is validated with `zoneinfo`; a missing or unknown value reads as UTC and is never a 4xx. The client refetches it when a `feed` or `agent_finished` socket message arrives (see below), once a minute while the panel shows a running line, and at local midnight; `GET /feed/history` stays for the reconnect gap fill.

`GET /api/work/history` returns finished runs, newest first, `{tasks, total, total_cost_usd, failed_total}`; each run carries a one-line `outcome`. With `group=issue` it returns `{groups, total, summary, runs_total, total_cost_usd, failed_total}` instead: `total` counts groups, each group (`key` `issue:<n>`, which also takes a PR-only run of a PR another run links to that issue, `pr:<n>` or `run:<id>`) holds its matching `runs`, a `title` (null when the tracker lookup is down or slow), the server's `state`, `state_label`, `state_color`, `state_inputs` and a `result` line, and `summary` (`groups`, `merged`, `need_you`, `failed`) covers every matching group. The filters select runs; a group's state ignores them. The two failed counts differ: `failed_total` counts failed runs (ignoring the result filter, it feeds the Failed tab badge), `summary.failed` counts groups whose newest finished run failed (the totals line). `groups` counts issues, PRs with no issue and lone runs, which the page words as "issues and PRs".

`GET /api/work/actions` returns `{actions: [...]}`, the dashboard actions still running and the recent results (`{id, kind, label, issue, pr, status, message, started_at, ended_at}`, `status` one of `running`, `done`, `failed`, and a failure may add `fix`, the work item action that remedies it in `sova.work.state`'s `{id, label, style, handler, handler_args}` shape, which the card shows as a button); a success stays 20 s, a failure until `DELETE /api/work/actions/{id}` (404 for a running or unknown action). A tracked action that fails with anything but an `HTTPException` records "Internal error", the catch-all's text. `POST /api/work/issue/{n}/rebase` answers 202 `{status: "started", action_id}` at once and runs the rebase in the background, or `{status: "running", action}` while one already runs for the issue. Its failure message comes from the result's `cause` (`services/rebase_outcome.py`: one fixed explanation per `AutoRebaseFailure` and `RebaseFailure` value, the unresolved files named), never from its `error`, and its `fix` is a Retry rebase for a transient cause, an Address PR run for one the auto-rebase cannot get past (conflicts, the commit cap, a git stop, failing pre-push checks), and none when only the user can act (changes left in the stash). `POST /api/agents/{run_id}/stop` answers 409 with the reason when the dashboard does not hold the run (started elsewhere, or ended). A start refused because every slot is taken is a 409 whose `detail` is `{code: "no_free_slot", message, running}`, and it leaves no failed action, since the page queues the issue instead. An action from an unprefixed request (single-project mode) belongs to the default project, the key the status socket uses, so `actions_changed` reaches its tabs.

`POST /api/work/hidden/{number}` and `DELETE /api/work/hidden/{number}` add or remove an issue in `dashboard.hidden_issues` and return `{hidden: [...]}`; both are idempotent and accept an issue the tracker no longer has. Hiding changes no label, tracker state, queue entry or supervisor decision. `PUT /api/issues/{number}/priority` takes `{priority}` (one of `blocker, critical, high, medium, low, undefined`): 200 on success, 400 with the adapter's message when the tracker has no such level (Jira with no matching name among the priorities the issue's project allows, and always for `undefined`), 502 on a tracker failure, 503 when config is unavailable. It drops the graph, queue and shared-build caches so the next board request ranks with the new priority. On GitHub the whole read, add and delete runs under one lock per repository and issue shared by every adapter instance in the process, and label names match without regard to case, as GitHub does. `PUT /api/issues/{number}/assignee` takes `{assignee}`, a GitHub login or a Jira display name as the board spells it, or `""` for nobody: that person becomes the only assignee. It answers and drops the caches the same way; its 400 means the tracker cannot assign that person (GitHub drops one without access silently, so the adapter checks the answer; Jira finds no single user of that name, or refuses the assignment or the clearing). `PUT /api/issues/{number}/labels` takes `{label, present}` and adds that one label (`true`) or removes it (`false`), answering `{issue, added, removed}`; every other label stays, except that adding one of `agent:ready`, `agent:interactive-recommended` and `agent:human-only` removes the other two (`labels_replaced_by()`), which `removed` then names whether or not the issue had them. It answers 502 on a tracker failure and 503 when config is unavailable, and drops the same caches as the priority route. Its 400 means a `priority:` label (use the priority route), or a change the tracker cannot make: GitHub lacks the label (only a label SOVA owns, `label_catalog.py`, is created when it is missing), a Jira label cannot hold a space, or Jira refuses the write (400 or 403).

### Status Socket Messages

`/ws/agents/status` (also `/p/{slug}/api/ws/agents/status`) is the one socket a browser tab opens; `static/js/core/socket.js` shares it between the sidebar and every page. Each message is a JSON object with a `type`:

| `type` | Body | Sent |
|--------|------|------|
| `status_update` | `runs: [...]`, one `AgentStatus` per active run, including `time_in_step_ms` with `time_in_step_known` and `last_output_age_seconds` (seconds since the created_at of the run's highest-numbered stored output line, read with one `ix_output_lines_run_lineno` index probe per active run rather than a scan of its lines, `null` before the first); the Work page's running cards and `run_detail.html` show both through `runActivityHtml()` (`static/js/core/status.js`), as plain facts with no quiet or stuck styling and no last-output segment while it is `null`, patch them from each message, and re-seed them after a full render from the cached push advanced by `advanceRunStatus()` | every 2 s |
| `status_unavailable` | none | the status fetch failed; the socket is up but proves nothing is fresh |
| `agent_finished`, `graph_invalidated` | per `broadcast_event()` | on the event |
| `feed` | `event`: a feed event as `FeedEvent.to_dict()` | each event the process emits, in order (process-wide: a feed event carries no project, so every project's sockets receive every event, as with `/feed/stream`); `js/feed/activity.js` ignores the body and refetches `GET /feed/activity` (it also refetches on `agent_finished`) |
| `activity` | `data`: the `GET /agents/active` payload | when it differs from the last one sent |
| `activity_unavailable` | none | the activity build failed; the client marks its value unknown |
| `handoff` | `data`: the `GET /handoff` payload | when it differs from the last one sent (checked every 6 s) |
| `handoff_unavailable` | none | the handoff build failed; the client shows a gray "Checkpoint status unknown" banner in place of the checkpoint banner without refetching (the dot keeps the activity state) |
| `actions_changed` | none | a dashboard action started or ended (`services/action_registry.py`); the client re-fetches `GET /work/actions` |
| `work_items_changed` | none | a rebuild of the work-items (the producer runs one about once a minute) or a board snapshot produced a different payload (or recovered from a failed rebuild), or a dependency graph rebuild replaced a different graph (a board that answered from the previous graph reloads onto the new one); the client re-fetches `GET /agents/work-items` or `GET /work/board` |
| `handoff_changed` | none | reserved: the client re-fetches `/handoff` on receipt; the server does not emit it (the `handoff` message carries the payload) |
| `conversation` | `event` (`turn_started`, `tool`, `text`, `turn_finished`, `proposal`), `conversation_id`, `message_id`; `text` on `tool` and `text` (one tool line, or one block of answer text, as a delta); `status` (`done`, `stopped`, `failed`), `error` and `cost_usd` on `turn_finished`; `proposal` (the stored proposal, as `GET /conversations/{id}` lists it) on `proposal`, sent when a proposal is stored or decided | each step of a feed-panel conversation turn, to the sockets of the conversation's own project only (`routers/conversations.py`); the stored messages are the source of truth, so `js/feed/conversations.js` applies a delta only to the conversation it names and refetches `GET /conversations/{id}` on `turn_finished` and in its `onOpen` |

One producer per project builds these messages; a producer past its loop is tracked in `_draining`, so `cancel_all()` still stops it at shutdown. The client sends one message of its own: `{"type": "work_visible", "visible": bool}`, which the Work page sends on every socket open, visibility change and `pagehide` (a reconnect while hidden reports `false`). While at least one socket of a project reports a visible Work page, the server runs one GitHub probe for that project (below); anything else a client sends is ignored.

A change message carries no payload: the HTTP endpoint stays the single source of payload shape. `activity` and `handoff` payloads are encoded once with `jsonable_encoder()`, the form the HTTP endpoint serves, and the same object is both digested and sent. `GET /agents/work-items`, `GET /work/board` (one snapshot per project, milestone and owner) and the project-wide `GET /handoff` answer from a last-result snapshot (`snapshot_service.py`): the last good payload at once, a background rebuild (one in flight per kind and project) when it is older than 5 s, and an explicit error, never an empty payload, when the very first build fails. `GET /agents/work-items` and `GET /work/board` add `snapshot: {age_seconds, refresh_failed, last_error}` (kept out of the change digest, as are the clock-driven `elapsed_seconds`, `age_seconds`, `down_seconds` and `cooldown_seconds`); `refresh_failed` means the latest rebuild failed and the payload is older than the refresh interval. A handoff write (`/handoff/execute` once its start succeeded, `/handoff/clear`) drops the handoff snapshot so the next read waits for a fresh build, while a hide, queue or priority write keeps the board snapshots answering and rebuilds them (`refresh_board_snapshots()`), and the writing request awaits that rebuild (`board_rebuilds_settled()`, after any lock, for at most `WRITER_WAIT_SECONDS`, 5 s, since the write is already saved) before it returns, so only the writer waits on the tracker and every other tab hears `work_items_changed` once the rebuilt board differs. A failed refresh or wait after a saved write (hide, queue or priority) is logged, never answered as an error. Board keys are kept per project, milestone and owner for 10 minutes after their last request (refreshed every producer tick while a visible Work tab is connected, `keep_board_keys_alive()`), at most 8 per project (the least recently requested is dropped with its snapshot). A source change rebuilds the snapshots in the background instead (`request_refresh()`: one asked for during a build runs once more after it): `invalidate_work_item_caches()` (`sova/runs/finalize.py`) drops the PR, queue, verdict and merged-PR caches and requests the rebuild. It runs when a dashboard-spawned agent exits (before its terminal status is written; the announcement after the rollback drops the queue and verdict again but not the PR list), when the status producer sees a run leave the active set (one the dashboard's finalize did not already cover, `finalized_run_ids()`), gain a `pr_number` or finish `create_pr` or `monitor_ci` (`work_refresh_service.board_transitions()`; a run that only starts or changes step rebuilds the snapshots without invalidating; a move no snapshot rebuild will report, as when every board key lapsed, sends `work_items_changed` directly; a failed invalidation keeps the previous tick's runs, so the next tick retries it), and when the GitHub probe sees a changed list: every 15 s while a visible Work tab is connected, `If-None-Match` on the PR and issue lists sorted by update time (`sova/git/conditional.py`), where a 304 costs no rate limit and invalidates nothing, the PR list (20 items, still one request) drops the PR, queue and merged-PR caches and the verdicts of the PRs that moved on it (every verdict of the project for the first page, an unreadable one, or a full page of new entries), the issue list the queue and work items and the cached dependency graph and rebuilds the graph Up next ranks from behind the old one (`request_graph_rebuild()`; a changed graph rebuilds the snapshots), and a rate-limited probe waits 5 minutes. The issues endpoint lists PRs too, so its page (20 items, still one request) counts as an issue change only when an item newer than the last page acted on is an issue, or every item is new; a page moved by PRs alone is left to the PR probe. A 200's new ETag is committed only after its invalidation ran, so a probe cancelled in between (its tab hid) sees the same change again. A changed answer that requests no snapshot rebuild (every board key of the project lapsed while its tab was hidden, or none built yet) sends `work_items_changed` itself (`on_unreported`), so a visible tab never stays deaf to GitHub. GitHub-tracked projects only. Invalidating the PR list also lifts the 30 s pause after a failed PR fetch, so a change the probe reported is fetched at once. A `handoff` whose content changed (a digest without clock-driven fields, so an identical resend or the same handoff after a `handoff_unavailable` counts as unchanged) rebuilds the work snapshots, and the Work page reloads its board on it too, comparing the same content without the clock-driven fields (the first `handoff` after a socket opens only records, since the open's catch-up already loads). A read for one issue (`GET /handoff?issue=`) is built on the spot. A message never replaces a connect-time catch-up: a new socket receives nothing until the next change, so a client fetches the current value over HTTP in its `onOpen`. `GET /feed/stream` (SSE) remains for non-browser clients; the browser no longer opens it.

### Conversations

The feed panel's conversation tabs (issue #1544, `routers/conversations.py`, `services/conversation_service.py`). Every route resolves its project from the request and the service checks the row's own `project_dir` binding, so an id from another project answers 404.

| Route | Body | Answer |
|-------|------|--------|
| `GET /conversations` | none | `{open: [...], past: [...], running: N}`: open conversations (the tabs) oldest first, the newest 50 closed ones newest first (`_MAX_PAST`); each `{id, title, issue_number, runtime, status, total_cost_usd, running, created_at, updated_at}` |
| `POST /conversations` | `{issue?, message?}` | `{conversation, turn}`; `turn` is `null` without a message, else the `{user_message, assistant_message}` pair of the started turn. A refused first turn (409) leaves no conversation behind |
| `GET /conversations/{id}` | none | the conversation plus `messages: [{id, role, content, tools, status, error, cost_usd, created_at}]` and `proposals` (oldest first, see "Conversation Action Proposals"); a running answer carries the text streamed so far (the catch-up fetch) |
| `POST /conversations/{id}/messages` | `{text}` | `{user_message, assistant_message}`; 409 with the reason when `conversation.max_concurrent` turns run in the project or this conversation already runs one (nothing is stored, so the client keeps the text); 400 for empty or over-long text |
| `POST /conversations/{id}/stop` | none | `{stopped: bool}`; the partial answer is stored with status `stopped` |
| `POST /conversations/{id}/close`, `/reopen` | none | the conversation; close stops a running turn first and moves it to `past` |
| `DELETE /conversations/{id}` | none | `{deleted: bool}`; stops a running turn first, `false` when already gone. 409 while an action confirmed in it still runs (`executing`), so that action's outcome is stored; nothing is deleted or stopped |
| `POST /conversations/{id}/proposals` | `{kind, params, reason}` | `{proposal}`, stored `pending`; internal to the `sova_propose_action` MCP tool and executes nothing. 422 with the registry's reason (nothing stored) or when `params` exceeds 65536 characters as JSON, 409 when no turn of the conversation runs (read again under the admission lock, so a turn that ended while the preview was built stores nothing), the turn already proposed `MAX_PROPOSALS_PER_TURN` (5) actions or the same action is pending (one card per action: the spec's "store both, the second confirm sees a changed preview" is replaced by this refusal at propose time). A new drafted issue (`file_issue` without `comment_on`) supersedes the conversation's earlier pending drafts: each ends `dismissed` with `outcome` "Superseded by #N" and is announced on the socket before the new card |
| `POST /conversations/{id}/proposals/{pid}/confirm` | `{fingerprint, comment_on?}`: the card's preview; `comment_on` is a drafted issue's "Add to #N as a comment instead", one of the overlapping open issues the card listed (else 422, nothing done), posting the draft's body there and creating no issue. With `comment_on`, `fingerprint` must equal the stored draft's (else `changed` with the stored proposal and nothing claimed) and the draft's recomputed preview must still match it (else `changed` with the new preview) | `{outcome, proposal}`; `outcome` is `executed`, `changed` (nothing ran; the proposal is `pending` again with the new preview and `notice`), `refused` (the preview is blocked now; nothing ran, still `pending`) or `failed` (`proposal.outcome` is the server's reason; a failure before anything ran, when the preview could not be rebuilt, leaves the proposal `pending` with the reason in `notice`; so a client keys off `proposal.status`, never `outcome` alone: a `failed` outcome on a `pending` proposal is not terminal and the card keeps its Confirm button). 409 when the proposal is not `pending` (decided, or another click claimed it first): nothing is done. 404 for a proposal of another conversation. An outcome the database would not store after retries is still answered (200), with a note that it could not be stored in the field the card shows |
| `POST /conversations/{id}/proposals/{pid}/dismiss` | none | `{proposal}` with status `dismissed`; nothing is executed. 409 when it is not `pending` |

`GET /issues/explain?issue=N` (or `?run_id=N`) is the read-only route behind the `sova_explain_issue` MCP tool (`mcp_service.explain_issue()`). Each section (`issue`, `runs`, `failed_step`, `last_output_lines`, `pr`, `handoff`, `worktree`) carries `status`: `ok` with its fields, `unavailable` with the `reason` it could not be read, or `not_applicable` (no runs, no PR, no handoff); an issue with no runs answers `runs: {status: "ok", runs: []}`. `pr.work_state` is a section of its own inside `pr` (same `status` rule, `not_applicable` once the PR is not open): `state`, `label`, `reasons` (the resolver's sentences, the last one the rule that matched) and `waiting_findings` (as on the Work board), from the resolver the PR's card uses. `untrusted_sections` names the sections holding tracker text, and the MCP tool adds `untrusted_note`. 400 for neither or both targets, 404 for an unknown run id.

### Agent Output Sequence Numbers

`GET /agents/{run_id}/output` returns `seq` next to `lines` and `total`, and the `connected` event of `GET /agents/{run_id}/output/stream` carries `{"seq": N}`. Both are `AgentState.output_seq`, the count of lines the in-memory agent has buffered over its life (the 5000-line deque evicts, so its length cannot stand in). `_buffer_line()` counts and publishes a line in one step, with no `await` between, and the endpoints read the number with no `await` before they read the lines or subscribe, so a snapshot at `seq` and a stream connected at `seq` overlap by exactly the difference. The log viewer uses that to drop the lines its backfill and the stream both carry, on a first open as well as a tab return. The field is `null`/absent when the agent is no longer in memory (the log then comes from disk), and a client must fall back to text matching there. The field is additive: a client that ignores it behaves as before. The count is only exact if the stream delivered every line, and `OutputStreamService.publish()` drops a line for a subscriber whose queue is full, so the stream also emits an `event: gap` (empty JSON object) ahead of the next line after any drop; a client that relies on `seq` must treat it as "this stream has a hole" and re-read the run instead of continuing (the log viewer abandons the stream and polls from line 0).

### Agent Output Write Times

Every read path carries each line's write time. `GET /agents/{run_id}/output` returns `times` beside `lines`: a list of the same length, each entry the moment the line was buffered as ISO 8601 UTC, or `null` for a line with no recorded time (the legacy log-file fallback). `lines` and `seq` are unchanged. `total` is the cursor after the returned lines: the lifetime line count (`seq`) while the agent is in memory and lines come back (so a client that cursors on `total` never re-reads the tail an evicting deque still holds), `since` plus the lines returned otherwise. The `output` SSE event's `data` is one JSON object `{"time": <ISO 8601 UTC>, "text": <line>}`, replacing the hand-escaped text; `connected`, `gap` and `done` are unchanged, and a client that meets a non-JSON `output` payload (an older server) treats the whole payload as the text with no time. `AgentState.output_times` is a deque index-aligned with `output_lines` (same cap); `AgentState.buffer()` is the only writer of both and of the sequence count (`_buffer_line()` calls it, then publishes), and `get_output()` logs `output_times.misaligned` once, sets the sticky `AgentState.times_misaligned` flag and answers `null` times from then on if the two lengths ever differ (a 500 would hide the text too; equal lengths at the cap would no longer prove alignment once they drifted), so the deque, `output_seq` and the stream always count identical lines. `core.output.read_lines()` returns `(lines, times, total)`, a row's `created_at` being `OutputLine.created_at`, the `write_line()` time (rows stored before that fix share their flush time). The client treats a run whose times all fall in the same whole second, or are all `null`, as having no time column. `since` counts the run's lifetime lines (`seq`) while the agent is in memory (the same as an index into the deque until the 5000-line deque evicts, and still valid after) and is a stored `line_number` once it is not, so the shared stream helper uses the `seq` of a read as its next cursor while the answer carries one, and the stored `total` while it does not, never a count of lines drawn. When an answer switches between the two (the agent left memory, or came back) the helper discards it and re-reads from `since=0`, since the stored rows of an engine-persisted run are not the lines it streamed; after a server `done` on a run the page still shows live it re-reads from `since=0` (the renderer draws only what is new) and stops polling once a read of an agent no longer in memory adds nothing, remembering the page's status so a re-render of a paused run does not restart it. The run page draws agent text as preformatted rows, not rendered markdown. Every time leaves the endpoint through `iso_utc()`, so a naive SQLite `created_at` still carries an explicit `+00:00`.

### Request Models (Pydantic v2)

All POST/PUT endpoints use `BaseModel` subclasses with validators:

```python
class StartAgentRequest(BaseModel):
    issue: str = ""
    role: str | None = None
    force: bool = False
    resume_run_id: int | None = None
    pr_number: int | None = None

    @field_validator("issue")
    @classmethod
    def validate_issue(cls, v: str) -> str:
        value = v.strip()
        if value and not value.isdigit():
            raise ValueError("issue must be a numeric string or empty for issue-less runs")
        return value
```

### Error Handling

An error is a non-2xx status with a `{"detail": ...}` body, raised as `HTTPException`; never a 200 body carrying `{"error": ...}`. An `ok: false` field is only for a check whose answer is "unavailable" (a connection test whose probe ran and returned that the component is down: a 200), never for a failure to run the request (a probe that raised, or a component that could not be built: a 502 or 400 with a fixed detail). An unexpected exception is left to propagate: the catch-all handler in `create_app()` logs it and answers 500 `{"detail": "Internal error"}` (full rules: docs/error-handling-guidelines.md, "Dashboard Route Failures"). `POST /agents/planner/create-issues` answers `{"created": [...]}` on success (no `errors` key; the page was its only consumer), and a partial failure is a 502 whose `detail` is `{message, results}`. `POST /settings/labels/create` follows the same rule: a 502 whose `detail` is `{message, created, errors, errors_truncated}` when any label could not be created (the others stay created, each error a fixed per-label reason, never `gh` output), and `POST /supervisor/plan/approve` answers 503 when the engine cannot be built (nothing ran, and the taken decisions are merged back into the plan, never written over a plan the daemon saved meanwhile).

```python
raise HTTPException(status_code=404, detail="Role not found: {name}")
raise HTTPException(status_code=409, detail="Run already in terminal state")
raise HTTPException(status_code=502, detail="Failed to create the issue on the tracker")
```

**SonarCloud S8415**: every endpoint that raises `HTTPException(status_code=N)` must declare `responses={N: {"description": "..."}}` in the route decorator. Without it, the quality gate fails.

```python
@router.post("/fleet-insights/propose-issue", responses={502: {"description": "Tracker rejected the issue"}})
async def propose_issue(req: ProposeIssueRequest):
    ...
    raise HTTPException(status_code=502, detail="Failed to create the issue on the tracker") from exc
```

### HTTP Status Codes

| Code | When |
|------|------|
| 200 | Success (default) |
| 400 | Invalid request beyond Pydantic scope (missing project), a missing or unparsable `sova.toml`, or a component the config cannot build (`ComponentMisconfiguredError.user_message`), or no opener for the editor |
| 404 | Resource not found (run, role, spec, batch) |
| 409 | State conflict (run already terminal, role name taken, the task queue changed since the edit read it) |
| 422 | Pydantic validation failure (auto-generated by FastAPI), or a project config failing validation (the detail names the fields) |
| 500 | Unexpected failure, from the catch-all handler only (fixed body `{"detail": "Internal error"}`) |
| 502 | The route was asked to act on an external system and that call failed or was rejected (a tracker write, a `gh` command, a provider probe that raised or a component that failed to build; a probe that ran and reported the component down is the 200 `ok: false` answer), with a fixed detail naming it |
| 503 | The route serves data from a source it could not read or write, so a retry may succeed (task source or fleet scan reads, provider enumeration, the project config or database) |

The 502 and 503 split is one rule, stated in docs/error-handling-guidelines.md, "Dashboard Route Failures": 502 is an action that failed, 503 is a data source that is unavailable.

### Command Starts and the Command Sync

- **`start_command()` result** (returned by `POST /agents/command` and, with an `action` key added, by `POST /handoff/execute`): `{"status": "started", "pid", "run_id"}`, plus `notice` (one line) when a stale project or branch copy of a safety-critical command was replaced by SOVA's current recipe, e.g. "Ran SOVA's current /address-pr; this project's copy is older.", or when an `address-pr` start removed the issue's human-only or needs-spec label (both, joined by a space, when both happened). A client shows `notice` in the action's success message when present; the Work card and the tracked action put it after "Started /<command>". The refusal for a recipe that cannot be rendered is `{"code": "stale_command", "error": "Could not load the current /<command> recipe. <cause>"}`, a failure (HTTP 409 on `/agents/command`, FAILED on `/handoff/execute`), never a start with the stale copy (docs/architecture-deep-dive.md, the stale-copy entry).
- **`POST /setup/commands/sync`** adds `worktrees` to its response: `null` when the request synced no commands (an explicit empty `filenames` selection included), else `{"refreshed": [...], "busy": [...], "committed_copy": [...], "failed": [...], "error": null | str, "summary": str}`. Each list names worktrees by branch (by directory when detached): `refreshed` had their rendered commands and skills brought up to the primary checkout, `busy` have a live agent and were left alone, `committed_copy` track a rendered file that differs from the primary's (it stays until the branch is rebased), and `failed` hit a copy or git error. `error` is set, and no worktree touched, when the running agents could not be read. `summary` is the one line a status line shows ("Worktrees: 2 refreshed, 1 busy."), empty when the project has no worktrees.
- **Card failures**: `actionStatusHtml()` (`static/js/core/action-state.js`) shows a failure's first sentence and puts the rest behind a "Details" toggle, so a server message should lead with a short sentence that stands on its own.

## gh CLI Integration

### JSON Parsing Rule

Always wrap `json.loads(result.stdout)` in try/except. `gh` can return empty stdout on success:

```python
try:
    data = json.loads(result.stdout)
except (json.JSONDecodeError, TypeError):
    return []
```

### `gh pr create` Returns URL, Not JSON

Unlike `gh pr view --json`, `gh pr create` outputs the PR URL as plain text:

```python
pr_url = result.stdout.strip()
pr_number = int(pr_url.rstrip("/").split("/")[-1])
```

### PR Reviews vs Comments

| Method | API | Result |
|--------|-----|--------|
| `post_pr_comment()` | `gh pr comment` | Conversation-level comment in timeline |
| `post_pr_review()` | `gh api repos/{repo}/pulls/{pr}/reviews` | Formal review with inline code comments |

`post_pr_review()` sends JSON via stdin (`--input -`). If inline comments fail (422 from GitHub), it retries body-only. GitHub returns 422 for `APPROVE`/`REQUEST_CHANGES` on own PRs; always use `event="COMMENT"` and state the verdict in the body text.

### GraphQL

Use `gh api graphql -f` for string parameters:

```python
result = await self._gh("api", "graphql", "-f", f"query={mutation}", "-f", f"projectId={id}")
```

## Adapter ABC Contract

`TaskAdapter` in `sova/adapters/base.py` defines 24 abstract methods (`set_priority` takes a `Priority` level and raises `PriorityUnavailableError` when the tracker has no equivalent; `set_assignee` replaces who is assigned and raises `AssigneeUnavailableError`, where `assign_to_user` only logs a failure; `change_labels` adds and removes labels for a person and raises `LabelUnavailableError`, where `remove_label` only logs a failure):

| Category | Methods |
|----------|---------|
| Read | `list_tasks`, `get_task`, `get_state`, `get_pr_reviews` |
| State | `transition_state`, `assign`, `add_label`, `remove_label`, `change_labels`, `set_assignee`, `get_available_transitions` |
| Content | `post_comment`, `post_pr_comment`, `post_pr_review`, `edit_body`, `link_pr` |
| Create | `create_issue` |
| Priority | `set_priority` |

Constructor: `__init__(self, repo: str, github_user: str = "")`.

Supporting dataclasses: `Task`, `TaskFilters`, `PRReview` (with `is_bot` field).

## LLM Output Formats

Two CLI output modes for Claude Code (`sova/llm/providers/claude_code.py`):

| Mode | Flag | Format |
|------|------|--------|
| Batch | `--output-format json` | `{result, total_cost_usd, usage, session_id}` |
| Stream | `--output-format stream-json` | JSONL: `type=assistant`, `content_block_delta`, `result` |

Stream parsing in `sova/runs/output.py`:
- `assistant` messages: concatenate `content[].text` blocks
- `content_block_delta`: extract `delta.text`
- `result`: extract cost for tracking
- Malformed lines: return raw text (graceful degradation)

## Handoff Models

Two Pydantic models for inter-agent state (`sova/ipc/handoff.py`):

**HandoffAction**: button definition:
- `id`, `label`, `style` (`approve|neutral|danger`), `mode` (`agent|claude-command|shell`)
- `command`, `args`, `auto_execute`

**DashboardHandoff**: file-based state:
- `source`, `status` (`awaiting_action|completed|failed`), `issue`, `pr_number`
- `summary`, `next_actions` (list of HandoffAction)

Written to `handoff-{issue}.json` per issue for parallel isolation.

## Conversation Action Proposals

`sova/dashboard/services/conversation_actions.py` is the registry the conversation proposal routes call (routes: "Conversations" above). `services/conversation_proposals.py` stores each proposal in `conversation_proposals` (`docs/database-guidelines.md`), moves it from `pending` to `executing` with one conditional update that also records `decided_by` and `decided_at` before calling `confirm_action()`, and writes the outcome back (retried `_FINISH_ATTEMPTS` times; a write that still fails is logged with the outcome at error level and answered unsaved, never a 500). A proposal that waits again (`changed`, `refused`) has its `decided_by` cleared. Admission and storage of a proposal hold a lock per conversation; its preview is built before the lock, so a slow tracker search never holds up another conversation. A proposal as `GET /conversations/{id}` and the `proposal` socket message carry it: `{id, conversation_id, message_id, kind, label, params, reason, preview, status, notice, outcome, result, warning, decided_by, created_at, decided_at}`, `status` one of `pending`, `executing`, `executed`, `failed`, `dismissed`; `message_id` is the answer of the turn that proposed it. A confirm a restart left `executing` is failed at startup (`fail_interrupted_proposals()`, from `mark_interrupted_turns()`; only this project's conversations, and an outcome whose row was already moved out of `executing` is logged as `conversation.proposal_outcome_not_written`), keeping who confirmed it, and never re-run. Every turn's prompt lists the conversation's newest 20 proposals with their status, reason, warning and result (`prompt_lines()`), as untrusted data, so the agent learns each decision on its next turn whether or not its session resumes.

- `propose_action(kind, params, reason, ctx) -> (Proposal, Preview)`, or `ProposalRejected` whose message is the reason to return (nothing is stored). A preview that fails unexpectedly (gh, the database, a config load) is a `ProposalRejected` with a fixed reason, never an uncaught exception. `ctx` is an `ActionContext(project_dir, github_user, confirmed_by="")`: `confirmed_by` is the dashboard user who clicked confirm, when the dashboard knows one, and the audit (a step marked done, the Activity line's metadata) records it, else `github_user`. An id must be a plain number of at most 18 significant digits (it fits a 64-bit column); leading zeros are dropped, so any malformed id is a `ProposalRejected`, never a raised `ValueError`.
- `Preview.to_dict()`: `{"kind", "summary", "lines", "blocked", "facts", "fingerprint"}`. `lines` is what the card shows, one action or skip per line (a cleanup lists each worktree path and branch, each skip with its reason, and each stash as "Stash reported, not dropped"; a draft shows its quality score, threshold and overlapping open issues). `blocked` is "" when confirming may run, else the reason it may not.
- `confirm_action(proposal, shown_fingerprint, ctx) -> ConfirmResult(status, preview, reason, result, warning, ran)`: `status` is `executed` (`result` holds what was done, and one Activity line is emitted under category `conversation` with `metadata.outcome` `executed`; `warning` is set when it only partly succeeded, such as an issue filed but not added to the board or a cleanup that removed some targets and failed on another, and the line then reads "Partly done" and names it; a cleanup that removed nothing is `failed`), `changed` (the preview moved since the card showed it; nothing ran, `preview` is the new one to show), `refused` (the preview is blocked or its target is gone; nothing ran) or `failed` (the preview could not be recomputed, which sets `ran` False and lets the proposal wait again, or the service refused or failed, including an unexpected exception; `reason` is the server's reason to show on the card: a service's own refusal text, or a fixed message when an unexpected exception was logged, never the exception's text). A failure while executing also emits one Activity line ("Failed from a conversation: <summary>. <reason>", `metadata.outcome` `failed`, through `emit_confirm_failed()`), so every confirm that ends an action leaves one line; `changed`, `refused` and a preview that could not be recomputed ran nothing and emit none. `confirm_action()` never raises for a registered kind (a service result that is not a dict is wrapped as `{"result": ...}`), so the caller can always move the stored proposal out of executing. The start, stop, resume, mark-step-done-and-resume and handoff kinds resolve their agent pool from the request's project context, so call `confirm_action()` inside the request scoped to `ctx.project_dir`, never from deferred work; they fail without running anything when the request's project is another one.

| Kind | Params |
|------|--------|
| `cleanup_after_run` | `issue` (number or JIRA key; a GitHub issue's targets are eligible when it is closed or their branch's local tip is the head of a merged same-repository PR, read from the configured `github_repo` as `github_user`; such a branch is deleted even after a squash merge with its remote branch gone, and one with commits after its merged PR is a skip; confirming removes only the targets the preview listed) |
| `mark_step_done_and_resume` | `run_id`, `step` (the run's failed step: the newest step whose latest execution failed, so an earlier failure that was retried does not count; the step's original summary is kept after the note; when its resume was refused or crashed after the mark, the same proposal only resumes; blocked while no confirming user is known, since the mark records who confirmed it) |
| `reset_stuck_issue` | `issue` (refused on any fail-closed blocker; a live agent is checked again right before the rollback, and a triage rollback that left an agent label behind is a failure) |
| `start_run` | `issue`, optional `role` (defaults to `developer`, which the preview names and the start uses) |
| `stop_run`, `resume_run` | `run_id` |
| `handoff_action` | `issue`, `action_id` |
| `handoff_dismiss` | `issue` (clears only the handoff the preview showed) |
| `file_issue` | `title`, `body`, `labels`, optional `comment_on` (post the body to that open issue instead of filing) |
