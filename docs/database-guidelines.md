# Database Guidelines

ORM conventions, session management, and migration patterns for SOVA's async SQLAlchemy stack.

## Stack

- **ORM**: SQLAlchemy 2.0 async (`DeclarativeBase`, `Mapped`, `mapped_column`)
- **Async driver**: `aiosqlite` (default), `asyncpg` (PostgreSQL)
- **Sync driver (config bridge)**: `sqlite3` (default), `psycopg` (PostgreSQL); `pip install 'sova[postgres]'` installs both PostgreSQL drivers
- **Migrations**: Alembic with `render_as_batch=True` (required for SQLite `ALTER TABLE`)
- **Key files**: `sova/db/models.py`, `sova/db/session.py`, `sova/db/migrations/`

## Session Management

Always acquire sessions with the async context manager pattern:

```python
# CORRECT: auto-closes on exit
async with await get_session() as session:
    result = await session.execute(select(TaskRun))

# WRONG: leaks sessions on exception
session = await get_session()
result = await session.execute(select(TaskRun))
await session.close()
```

All session factories use `expire_on_commit=False` so attributes remain accessible after commit without re-querying.

For multi-project mode, pass `project_dir` to route to the correct DB:

```python
async with await get_session(project_dir=project_dir) as session:
    ...
```

A read-only report over other projects' SQLite files uses raw SQL through `read_only_db()`
(`sova/utils/sqlite_readonly.py`), never `aiosqlite.connect()` directly: a failed or cancelled open there leaves a
worker thread that fails once the event loop closes.

## Session Ownership

Every dashboard service is one of two kinds, and a service never mixes them.

- **Query service**: pure database reads and writes for one request (for example `resource_service`'s
  `get_resource_summary()`, `get_total_energy()` and `get_capacity_recommendation()`). It takes an injected
  `AsyncSession` as its first parameter and never opens its own; the router owns the session and its lifetime.
  A route opens it with the project it acts on (the `ActiveProject` dependency) and passes it in:

  ```python
  async def capacity_recommendation(project_dir: ActiveProject) -> dict:
      async with await get_session(project_dir=project_dir) as session:
          return await resource_service.get_capacity_recommendation(session, project_dir)
  ```

  Always pass `project_dir`, so the session binds to the database of the project being reported on.
- **Orchestration service**: spans subprocess, PID or filesystem work, or slow external calls (for example
  `sova.runs.recovery` and `agent_status`). It opens short-lived sessions itself, closes them before the slow step
  (`async with await get_session(project_dir=project_dir) as session:`), and never accepts an injected session,
  so no connection is held open across a subprocess call, a PID probe or a network wait. No helper inside an
  orchestration service takes a `session` parameter: one that only builds a query returns the statement for
  the open session to run (`sova.runs.recovery._newer_run_count()`), and one that runs on its own opens its session
  after the caller's has closed (`sova.runs.status._fetch_step_averages()`), so no second session opens while the
  first is still open. `sova.runs.status.get_all_agent_statuses()` reads its runs and steps in one session, closes
  it, then walks them (step progress, live process data) and opens one more short session per pipeline variant
  for the history averages. The listing is a best-effort snapshot, not one transaction.

A service that both accepts a `session` argument and opens its own is a bug: the caller cannot tell which
transaction a write lands in, and the injected session can outlive the work it was meant to cover.

## ORM Model Conventions

25 models in `sova/db/models.py`: `TaskRun`, `OutputLine`, `StepExecution`, `FailureRecord`, `CostRecord`, `TaskAssessmentRecord`, `IssueLifecycle`, `LifecyclePhaseRecord`, `CodeRabbitEvent`, `ResourceSampleRecord`, `ResourceSummaryRecord`, `ActionFeedback`, `OversightRun`, `OversightFinding`, `SupervisorDecision`, `PREvent`, `ProjectSetting`, `MergeQueueEntry`, `FeedEventRecord`, `BudgetOverride`, `PrRetro`, `Conversation`, `ConversationMessage`, `ConversationProposal`, `DismissedItem`.

`OutputLine.created_at` is the time `OutputWriter.write_line()` received the line; rows written before that change carry the flush time of their batch instead. `OutputLine.line_number` is allocated inside the insert transaction, under the run's write lock (`BEGIN IMMEDIATE` on SQLite, a transaction-scoped advisory lock on PostgreSQL, namespaced by the two-key form), as the next free number after the stored maximum, so two writers on one `task_run_id` never collide and a retried batch leaves no gap. A pipeline run's engine is its only persisting writer; the dashboard writes rows only for runs without an engine writer.

| Convention | Example |
|---|---|
| Type-annotated columns | `Mapped[str]` with `mapped_column(String(50))` |
| Decimal for money | `Numeric(10, 6)` with `Decimal("0")` default |
| UTC timestamps | `DateTime(timezone=True)` with `lambda: datetime.now(timezone.utc)` |
| `onupdate` for modified-at | `onupdate=lambda: datetime.now(timezone.utc)` |
| FK constant | `_FK_TASK_RUNS_ID = "task_runs.id"` |
| Indexes via `__table_args__` | `Index("ix_task_runs_status", "status")` |
| Input normalization | `@validates("issue_number")` strips `#` prefix |
| JSON columns | `Mapped[dict | None] = mapped_column(JSON)` |

A query for the latest row orders by its timestamp and then by `id.desc()`: equal timestamps otherwise make `limit(1)` pick either row.

## JSON Column NULL Gotcha

SQLAlchemy's `JSON` type defaults to `none_as_null=False`. Python `None` is stored as JSON text `"null"`, not SQL `NULL`.

```python
# This query only excludes true SQL NULLs (pre-migration or raw SQL rows):
TaskRun.handoff_json.isnot(None)
# It does NOT exclude ORM rows where handoff_json=None

# Use `if not handoff:` to catch both None and {}
# Use `if handoff is None:` only for NULL/json-null specifically
```

## Terminal Status Sets

Two related frozensets in `sova/core/state.py`:

```python
# State machine terminals (3 states)
_TERMINAL = frozenset({TaskStatus.DONE, TaskStatus.FAILED, TaskStatus.REJECTED})

# DB query terminals: a run no process is executing any more
TASK_RUN_TERMINAL = frozenset({"done", "failed", "rejected", "interrupted", "paused", "awaiting_approval", "stopped"})
```

Use `TASK_RUN_TERMINAL` for DB queries, `_TERMINAL` for state machine transition checks. "interrupted" is set by `recover_stale_runs()` for dead-PID cleanup.

## Idempotent Finalization

Multiple codepaths can finalize a TaskRun. Always guard:

```python
if task_run.status in TASK_RUN_TERMINAL:
    return  # Don't overwrite status, but still update cost
task_run.status = status
```

## Retention Sweeps

The dashboard lifespan prunes three tables at startup, per project, each with a day-count setting (at least 1):
`output_lines` (`cleanup_old_output()`, `output.retention_days`, 30), `feed_events`
(`FeedService.prune_old_events()`, `feed.retention_days`, 30) and `step_executions`
(`cleanup_old_step_executions()` in `sova/core/output.py`, `output.step_retention_days`, 365). The step sweep
deletes only the steps of a run that ended before the window with a status in `STEP_PRUNABLE_STATUSES`
(`TASK_RUN_TERMINAL` without `paused` and `awaiting_approval`, which still wait on a person and whose steps
`sova run --resume` reads). It walks the eligible runs that still have steps in id order, 100 runs per committed
batch, so one sweep never holds a long SQLite write lock and no batch re-reads the runs an earlier one finished.
Before a run's steps go, the names of its completed ones are added to its `assessment_json` under
`PRUNED_COMPLETED_STEPS_KEY`, and `_load_checkpoint()` (`sova/cli/commands/run.py`) reads them with the remaining
rows, so resuming a pruned failed or stopped run still skips the steps it finished. A running resume writes the
same key with the steps it skips as completed, which get no completed row of their own. `assessment_json` already
holds the run's other resume and pipeline state under named keys (the address cycle, the tier, the suitability
check, the approval markers), and every reader picks the keys it needs by name, so the extra key reaches no
consumer of the confidence score. Unlike the other two, the step sweep is not awaited by the lifespan: it runs as
a background task (`_step_retention_sweep()` in `sova/dashboard/app.py`), so a long first sweep after an upgrade
never delays the server accepting requests, and a shutdown cancels it, losing at most the batch in flight. Both
settings take effect at the next server start (`requires_restart`).
Its year-long default covers the Reliability page's longest window (365 days) and its six-month usage view, which
split developer runs by their step rows; a run whose steps were pruned still renders, with an empty step list.
Nothing references `step_executions.id`, so no cascade is involved. A failed sweep returns `None`, not 0.

## Migration System

### create_all vs Alembic

| Context | Method | Why |
|---|---|---|
| **Tests** | `init_db(run_migrations=False)` using `create_all` | In-memory DBs; dispose destroys data |
| **Production** | `init_db(run_migrations=True)` using Alembic | Adds columns to existing tables |

`create_all` only creates missing tables. It never adds columns to existing ones. Adding a column without a migration causes `OperationalError: no such column`.

### Adding a model column always requires a migration

This rule has been broken twice, and the failure is silent for months. Five columns were
added to the `Memory` model (`embedding` on 2026-06-30, then `retrieval_count`,
`last_retrieved_at`, `archived` and `health_score` on 2026-07-02) with no migration in
either commit. Consequences, all of which repeat for any column added this way:

1. **Every existing database breaks.** SQLAlchemy names every mapped column in its SELECT
   list, so one absent column takes down every query against that table. The whole memory
   subsystem (dashboard `/api/memory`, `sova memory search`, `sova memory health`) was dead
   for two months.
2. **New installs break too.** Production always replays the chain, so a column that exists
   only in the model is missing from a freshly created database as well.
3. **It cannot self-repair.** `alembic_version` records which revisions ran, not what the
   schema looks like, so a drifted DB is stamped at head and case 3 below skips the upgrade.
   The self-healing fallback does not help either: it fires only when Alembic raises, and
   `create_all` cannot alter an existing table.
4. **Tests cannot see it.** They build their schema with `create_all`, which reflects the
   model perfectly, so ORM and migration chain diverge invisibly.

`TestSchemaDriftGuard` in `tests/test_db.py` is the backstop. It builds one SQLite database with
`create_all` and one by replaying the migrations, reflects both, and fails on any difference in
either direction, in each of these aspects (one parametrized test per aspect, so a failure names it):

- tables and columns;
- column types, widths included (`VARCHAR(30)` against `VARCHAR(50)`);
- nullability;
- primary keys;
- foreign keys, by constrained columns, referred table and columns, and `ondelete`/`onupdate`
  (not by name: `Base.metadata` has no `naming_convention`, so `create_all` leaves a foreign key
  unnamed where a migration names it);
- unique constraints, by columns;
- indexes, by name, columns and uniqueness.

Server defaults are compared against `_MIGRATION_ONLY_SERVER_DEFAULTS`, an explicit list of the
defaults the chain gives a column and the model does not (81 of them, from early migrations; they
only matter to a raw `INSERT` that omits the column, since an ORM write sends the model's Python
default). A default that only one side has and is not listed fails, and so does a listed entry
that is no longer a difference, so the list cannot go stale. Meta tests prove the comparison
catches a column made nullable and a foreign key removed, on either side.

When the guard fails, fix the side that is wrong: add a migration for a model change, or change the
model when every real install already has the migrated form (migration 050 widened three model
columns that way). Listing a server default is the only allowed exception. Migration
`035_repair_schema_drift` repaired missing columns and indexes; migration 050 repaired the rest.

### SQLite WAL mode, synchronous, and busy timeout

After running migrations, `init_db()` calls `_enable_sqlite_wal(engine)` which runs
`PRAGMA journal_mode=WAL` (see "SQLite foreign keys" for why it must come after). WAL mode persists in the DB file after the first set. All
subsequent connections automatically use WAL without re-running the PRAGMA.

`_enable_sqlite_wal()` also calls `_register_sqlite_pragmas(engine)`, which registers a
SQLAlchemy `connect` listener running `PRAGMA synchronous=NORMAL` on every new connection.
Unlike `journal_mode`, `synchronous` is per-connection, so setting it once at startup would
only affect the first connection. NORMAL is the correct setting under WAL: it never risks
corruption, only the most recent transactions on an OS crash or power loss. Under the
default FULL, every commit pays an fsync, and with several agents plus the dashboard and
scheduler writing to one file, commits queue long enough that other writers exhaust the
30 s busy timeout and fail with "database is locked".

All SQLite engines are also created with `connect_args={"check_same_thread": False, "timeout": 30}`.
The `timeout` maps to `sqlite3.connect(timeout=30)` (Python's busy-wait duration in seconds).
This prevents instant `SQLITE_BUSY` failures when the old and new uvicorn workers briefly
overlap during a `--reload` restart. `PRAGMA busy_timeout` is redundant with `connect_args`
timeout: only the latter is needed since it applies to all pooled connections.

### Extracting a filesystem path from a SQLite URL

`_get_db_path_from_url()` (`sova/db/session.py`) is the sole place that turns a SQLite
connection string into a `Path`, and every caller (`init_db()`, `init_db_for_project()`,
`_backup_db()`) relies on it returning `None` for anything that is not a real file on disk.
Two forms are not real files and must resolve to `None`: an in-memory URL
(`sqlite+aiosqlite:///:memory:`, or a query-string form like `?mode=memory`), and a query
string appended to an otherwise-real path (`sqlite+aiosqlite:///path/to.db?uri=true`), which
must have the query stripped before `Path()` construction rather than be included verbatim.
Treating either as a real file risks creating a stray `:memory:` file on disk, or chmod'ing
and backing up the wrong (query-suffixed) path. This has recurred across two independent
PRs (#1239, #1240) hitting the same gap from different angles; when adding a new caller of
this helper, do not re-derive the path from the URL by hand.

### Cancellation and the write lock

SQLite holds the write lock of an abandoned connection until the owning process exits. A
task cancelled between `INSERT` and `COMMIT` drops its connection mid-transaction, and the
whole project database then becomes unwritable: no run can be finalized, the liveness
sweep cannot reclaim dead runs, and no new agent can be registered. Recovery requires
restarting the server.

Any DB write that can run on a cancellable path must therefore be shielded:

```python
await asyncio.shield(self._insert(records))
```

This applies to every writer on the agent-exit path, which `cancel_background_tasks()`
cancels with a 3 s timeout: `OutputWriter.flush`, `ResourceWriter.flush`, and
`ResourceWriter.write_summary`. When re-queuing buffered rows after a cancel, distinguish
the two cases with `asyncio.current_task().cancelling()`: if our own task was cancelled the
shielded write still completes, so re-queuing would duplicate rows; if the write itself was
cancelled before landing, the rows must be kept.

### Engine disposal after migrations

`_run_migrations()` returns `bool`: `True` if DDL was executed (Alembic ran at least one
migration), `False` if the DB was already at the head revision (fast path). For a file-backed
SQLite engine, `init_db()`/`init_db_for_project()` now dispose the engine once `_run_migrations()`
returns, regardless of that return value, before calling `_enable_sqlite_wal()`: see "SQLite
foreign keys" below for why this can no longer be conditioned on DDL having run. `init_db()` also
disposes whatever engine the module-level `_engine` previously pointed at before replacing it,
but only when that previous engine is no longer reachable through `_engines` (i.e. a second call
for the *same* project/url, which overwrites that dict entry in place) **and** the url is
file-backed (`_get_db_path_from_url(url) is not None`). An in-memory SQLite engine's connection
pool *is* the database (see `tests/conftest.py`'s `close_db()` warning), not just a reclaimable
cache of connections to one, so disposing it destroys data rather than freeing a pool; a
file-backed engine's pool is safe to reclaim this way because the data lives in the file, not the
pool. A second call for a *different* project/url leaves the previous engine's `_engines` entry
untouched, so it is not disposed either way: disposing it anyway would pull the pool out from
under any other caller still holding that factory via `get_session(project_dir=...)` or
`get_session_factory()`. Prefer `init_db_for_project()` for anything scoped to one project; it
only ever adds a new entry to `_engines`, never replaces the process-global
`_engine`/`_session_factory` another caller's bare `get_session()` depends on
(`sova/dashboard/routers/setup.py`'s `/api/setup/configure` route is the example this fixed: it
used to call `init_db()` and silently redirect every other request's default-path
`get_session()` onto the just-configured project for the rest of the process). `init_db()`'s
whole body (engine creation, migrations, WAL/pragma setup) runs under the same per-url
`_get_init_lock()` guard `init_db_for_project()` uses, so two concurrent callers resolving to the
same url (e.g. two requests both hitting `get_session()` right after startup) are serialized
rather than each creating an engine and racing to dispose the other's mid-migration.

### Migration conventions

1. **Use `batch_alter_table`** for all SQLite DDL (env.py has `render_as_batch=True`)
2. **Idempotent checks**: use `_column_exists()`, `_table_exists()`, `_index_exists()` helpers (defined in migrations 006, 008). A migration that adds a column to an existing table should also skip a table that does not exist yet (041's `_column_state()` returns None for it): a partial schema is completed by the create_all fallback, which builds the table with the column already present. A `drop_constraint()`/`create_foreign_key()` pair needs the same care: `Base.metadata` has no `naming_convention`, so a table built by `create_all()` (the pre-#1205 self-healing fallback's own path) gives a FK no name at all, not Alembic's generated one. Reflect the actual constraint first (`sa.inspect(op.get_bind()).get_foreign_keys(table)`), skip if it already matches the desired `ondelete`, and when dropping an unnamed one pass `naming_convention=` to `batch_alter_table()` so Alembic can assign it a deterministic name to drop by, rather than assuming the constraint carries whatever name a fresh migration-built chain would give it (migration 040 fixed exactly this)
3. **Sequential numbering**: `001` onward (not Alembic UUIDs)
4. **Pre-migration backup**: `_backup_db()` writes a WAL-consistent copy (`sqlite3.Connection.backup()`, not a byte-level file copy) immediately before DDL executes, inside `_run_migrations()` itself, not after. Only runs when DDL is actually about to run, and only for a database with tables. Keyed by the stored revision (`_pre_migration_backup()`, issue #1675): while `sova.db.migrate.pending` records an unfinished migration from that revision and `.db.bak` or `.db.bak.1` holds a copy taken at it (read from the backup itself with `inspect_backup()`), nothing is written, even when the failed attempt applied some steps and the stored revision moved past the recorded one (the record keeps the starting revision until head), so a start that fails and is retried never replaces the clean copy with what the failed attempts left; otherwise any existing `.db.bak` rotates to `.db.bak.1` first. The record is removed once the database runs at head (after the upgrade, or a rollback to the older release), so a database that comes back to a revision later is backed up afresh. An unversioned (pre-Alembic) database is always backed up before its stamp. A stored revision this code does not know (written by a newer SOVA) raises `UnknownRevisionError` before any backup, naming both revisions and `sova db restore <db>.db.bak`
5. **Narrowed fallback**: Alembic failing on a database that already has tables (pre-Alembic with real data, or behind head) re-raises instead of being swallowed, so `init_db()` fails loudly. `create_all` + stamp only runs for a genuinely fresh database (no tables, no `alembic_version`) in the first place
6. **Cross-process serialization**: `init_db()`/`init_db_for_project()` wrap both `_run_migrations()` and `_enable_sqlite_wal()` (WAL mode and pragmas, now run strictly *after* migrations, see "SQLite foreign keys" below) in a `flock()`-based lock file (`<db>.migrate.lock`, i.e. `sova.db.migrate.lock` beside the database: appended to the filename, not substituted for its suffix, so it cannot collide with a sibling SQLite file sharing the same stem), since the CLI, the dashboard/scheduler server, and every `sova run` subprocess are separate processes that can otherwise race the same `.claude/sova.db` with nothing stronger than SQLite's busy timeout between them. Released automatically if the holding process crashes. A hung (not crashed) holder is bounded too: acquisition polls with a non-blocking `flock()`, logs a warning naming the lock path after 5s of contention, and gives up with a clear error after 120s rather than hanging forever. The in-process guard (`_get_init_lock()`, an `asyncio.Lock`) is keyed per database url, not global, so `init_db_for_project()` calls for two different projects never queue behind each other even while one holds the cross-process flock for tens of seconds
7. **A hand-run Alembic command names its database**: `sova/db/alembic.ini` pins no `sqlalchemy.url`, and `env.py` (`_named_database_url()`) takes the URL from a `sqlalchemy.url` set on the Config, then `-x db_url=...`, then `SOVA_DATABASE_URL`, and refuses to run with none, so `alembic downgrade` never acts on a database its caller did not name (`alembic -c sova/db/alembic.ini -x db_url=sqlite+aiosqlite:////path/to/project/.claude/sova.db current`). `init_db()` is unaffected: it hands `env.py` an open connection.
8. **Never run a branch's migration on the live `sova.db`**: main then fails with "Can't locate revision". Point `SOVA_DATABASE_URL` at a copy made with `sova db backup`.

### The five alembic_version cases

Handled in `_run_migrations()` (`sova/db/session.py`):

1. **Fresh DB** (no tables): run all migrations from scratch; if this fails, fall back to `create_all` + stamp (the only case where that fallback is safe)
2. **Pre-Alembic DB** (tables exist, no `alembic_version`): stamp at current head; a failure here re-raises rather than falling back, since real data already exists
3. **Already at head** (version == `_get_alembic_head()`): verify the schema via `_find_missing_columns()`, logging an error naming any ORM column the database lacks, then return `False`; skip upgrade, dispose, and backup. The check compares names only, so it stays cheap enough for the startup path. It reports rather than repairs, because a column with no migration behind it cannot be recreated from the revision history
4. **Behind head** (version < head): back up, then upgrade to head; dispose pool. A failure during upgrade re-raises instead of falling back to `create_all` + stamp, since that would silently mask a partially-applied migration as fully applied
5. **Empty/corrupted `alembic_version`**: a missing row, or a row whose `version_num` is `NULL`/empty/whitespace-only, is dropped (`DROP TABLE alembic_version`) and treated as case 1; a version string that fails to resolve to a real revision (rather than a blank one) raises `UnknownRevisionError` before any backup when other tables exist, and self-heals like case 1 when none do. `has_tables` (used both to pick stamp-vs-upgrade and to decide whether a later failure may fall back to `create_all`) always excludes `alembic_version` itself from the table count, so a database whose only table is a corrupted `alembic_version` is correctly treated as "no tables at all", not as "real data present"

### `sova db status` / `sova db backup`

`sova db status` prints the current revision, the head revision, whether they match, and any
`_find_missing_columns()` drift; a database with no `alembic_version` table at all prints a
plain "not initialized" message instead of raising. Both read the database through
`inspect_schema()` (`sova/db/session.py`), which returns a `SchemaInspection` (`state` of
`no_file`, `no_tables` or `ready`, plus the revision, head and drift fields only meaningful when
`ready`) and never creates, migrates or stamps anything. `sova doctor` reuses it for its
`database schema` row, a warning (never a required failure, since `init_db()` migrates a database
that is behind on the next server start) naming an unversioned database, a revision behind head,
or missing ORM columns; a project with no database file gets no row, because the `database` check
already reports that. `sova db backup` calls the same
`_backup_db()` used internally before DDL, but with its own slots (`sova.db.manual`, `sova.db.manual.1`), so it
never rotates the pre-migration pair; it writes a WAL-consistent copy and prints the path
(or exiting non-zero when there is nothing to back up: no file yet, or an empty one). Against a
non-SQLite deployment (`SOVA_DATABASE_URL` pointing at Postgres) it instead prints an explicit
"backup is only supported for SQLite" message rather than the misleading "nothing to back up"
one, since the database is neither missing nor empty, backup for that backend is simply
unsupported. `_run_migrations()` logs the backup path it wrote (`_log.info`) whenever one is
taken, so the restore target is visible in the logs next to any migration failure that follows.
Both commands resolve their url via `_get_database_url(resolved_dir, create_dirs=False)`: the
default (`create_dirs=True`) path every other caller uses creates `.claude/` as a side effect of
just computing the path, which would leave a stray `.claude/` directory behind on a directory
that is not a SOVA project at all, just because a read-only diagnostic command was pointed at it.
`status` additionally checks the file exists before creating an engine against it, so it never
even opens a connection to a path with no database file.

### Daily backups and `sova db restore`

The server backs up every project's SQLite database once a day from `_periodic_recovery_loop`
(`sova/dashboard/app.py`, every 5 minutes), through `maintenance_service.run_daily_upkeep()` and
`sova/db/backup.py:run_daily_backup()`. The hub does it for each registered project, each with its own
config. Backups go beside the database: `.claude/sova.db.daily` (newest), `sova.db.daily.1`, and so on,
keeping `server.db_backup_generations` of them (default 7, at least 1; a lower value removes the surplus
at the next backup). They use the same Online Backup API write as the pre-migration backup
(`session._write_backup_sync()`, mode 0600, under `_migration_lock`), but in their own slots, so they
never rotate `.db.bak` and `.db.bak.1`. The new copy is written to `sova.db.daily.tmp` and the slots rotate
only after the write succeeded, so a failed backup (`daily_backup.failed` in the log, retried on the next
pass) leaves every older generation in place. The last-run time is the newest backup's mtime rather than a
stored date: a restart loop backs up at most once a day, and a server that was down for days backs up on
its first pass. A missing, empty or non-SQLite database is skipped with an info log. The same pass runs the
three retention cleanups (`cleanup_old_output()` with `output.retention_days`, the feed's
`prune_old_events()` with `feed.retention_days`, `cleanup_old_resources()`) once a day; they also run at
startup, so their clock is kept in memory and a restart starts it over. Each helper returns None when it failed
(never 0, a successful empty prune), and the clock advances only when all three succeeded, so a failed prune is
retried on the next pass (`daily_retention.incomplete` in the log) rather than a day later.

`sova db restore <backup> [--project DIR] [--yes]` replaces the database with a backup file (any of the
files above, a `sova db backup` copy (`sova.db.manual`), or a file kept elsewhere; a relative or symlinked path is resolved):

1. It refuses while a SOVA server is running: this project's own server or the multi-project hub (their PID
   files), or anything listening on the configured `server.host:server.port`. Stop it with
   `sova server stop` first. A standalone agent that is mid-write is also refused (a no-wait `BEGIN EXCLUSIVE`
   on the live file fails, and the command says to stop the agent); an agent holding the file idle is not
   detected, so stop agents first, and the pre-restore copy below covers that mistake.
2. It checks the file is a regular SQLite database that passes `PRAGMA quick_check`, opened read-only, and
   reads its `alembic_version`. A revision this code does not know means the backup was written by a newer
   SOVA, which this checkout cannot migrate and may not read: the command says so and restores only with
   `--yes`. So does a file with no `alembic_version` table at all (it may be another application's SQLite
   file): the command warns that it is not known to be a SOVA database and restores only with `--yes`. An
   older known revision is fine: the next server start migrates it to head.
3. Under the migration lock it copies the backup (opened read-only, so the backup file is never changed) to
   `sova.db.restore.tmp`, renames an earlier `sova.db.pre-restore` to `sova.db.pre-restore.<UTC timestamp>` so a
   second restore never loses the database the first kept (the newest five of these are kept, older ones are
   deleted), and keeps the current database as `sova.db.pre-restore`. If keeping the current database fails, the
   earlier copy is renamed back, so `sova.db.pre-restore` is never left missing. Only a file SQLite reports as not a database (`SQLITE_NOTADB`) or as malformed (`SQLITE_CORRUPT`, which a
   truncated file reports) is kept as a byte copy at 0600, with its `-wal` and `-shm` copied beside it as `sova.db.pre-restore-wal` and `-shm`; any other SQLite
   error (a locked database, a disk I/O error) aborts the restore with the live database untouched, and the
   command exits 1 with a one-line message rather than a traceback. It then
   deletes the live `-wal` and `-shm` sidecars (so SQLite cannot replay a stale log onto the restored file) and
   moves the copy into place with `os.replace`, so a crash leaves either the old or the new file, never half of
   one. A failure after that swap (setting the file's mode, pruning old pre-restore copies) is logged
   (`restore.housekeeping_failed`) and never reported as a failed restore. To undo a restore, restore
   `sova.db.pre-restore`.

Like `sova db backup`, it reports SQLite-only and exits 1 against PostgreSQL.

To roll back past a migration (a release whose migration broke something, or a downgrade to an older
release): stop the server, check out the older release, and restore the backup taken before the migration
ran, `sova db restore .claude/sova.db.bak` (or a daily backup older than the upgrade). Then start the
server. Rows written since that backup are lost from the live database but stay in `sova.db.pre-restore`.
Restoring a backup from before the migration while still on the new release also works: the next start
runs the migration again. Do not start an older release against a database already migrated past its head;
it cannot downgrade the schema itself, which is what the `--yes` warning above guards against.

### SQLite foreign keys

`_register_sqlite_pragmas()`'s connect listener sets `PRAGMA foreign_keys=ON`, so an `ondelete` rule (e.g.
`ondelete="CASCADE"` on `ResourceSampleRecord.task_run_id`) actually applies on SQLite the way it always has on
Postgres. `_enable_sqlite_wal()` (which calls `_register_sqlite_pragmas()`) must run only *after*
`_run_migrations()` has finished on the same engine, never before: Alembic's SQLite batch mode
(required for any `ALTER`/`DROP COLUMN`, used 8+ times already on `task_runs` alone) does
`CREATE tmp` / `INSERT` / `DROP TABLE <orig>` / `RENAME`, and with `foreign_keys=ON` that `DROP`
of a table other populated tables reference raises `IntegrityError`. `init_db()`/
`init_db_for_project()` therefore call `_run_migrations()` first, then unconditionally dispose the
engine (evicting any connection migrations opened before the pragma listener existed, so it is
never reused pragma-less for the rest of the engine's lifetime), then call `_enable_sqlite_wal()`.
That dispose is why engine disposal (see above) can no longer be conditioned on whether DDL
actually ran.

### Dropping the memory tables (migration 044)

`044_drop_memories_tables` removed the `memories` and `memory_edges` tables (issue #1464). Before dropping
anything it exports every row of both tables to one JSON file, `<project>/.claude/memories-export-<UTC timestamp,
microseconds>.json`, with the keys `memories` and `memory_edges`. `_run_migrations(engine, project_dir)` hands the
migration the project's `.claude/` through the Alembic config (`MEMORIES_EXPORT_DIR_ATTRIBUTE` in
`sova/db/session.py`, shared with the migration by name); `init_db()` called with no `project_dir` (allowed only
with `SOVA_DATABASE_URL` set) uses the ambient project context (`get_project_dir()`, `None` when no context is set)
only when that URL is the project's own `.claude/sova.db` file, so a database outside the project never exports into
its working tree. A run with no project (the bare `alembic` CLI, or a database outside every project) uses the SQLite
file's own directory, and any
other database falls back to the stable `~/.config/sova`, never the current directory. The absolute path, the row counts and where the location came from
(`project`, `database_file` or `fallback_state_dir`) are logged at WARNING as `db.memories_exported`. Each
machine or installation runs the migration on its own database and writes its own file. On a database shared by
several projects (unsupported, see "PostgreSQL: one database per project, never shared" below), only the project
whose process runs the migration first receives the export, and it holds every project's rows, told apart by the
`repo` column. Details:

- No file is written when both tables are empty or absent, and the tables are dropped in either case.
- A file is created exclusively (never overwritten; a name clash takes a numeric suffix) with owner-only mode
  `0o600` (it holds free-text agent output) and flushed
  before the drop. If the write fails, the migration raises with both tables intact and the database stays at revision 043.
- Keeping it out of version control: SOVA's own `.gitignore` covers `.claude/memories-export-*.json`, and for every
  other project the name prefix `.claude/memories-export-` is in `RUNTIME_STATE_PATHS`
  (`sova/git/artifact_exclusions.py`; `pathspec_include()` and `INFO_EXCLUDE_ENTRIES` expand a prefix without a
  trailing `/` to `.claude/memories-export-*`, which `tests/test_untracked_collisions.py` checks), so `git add -A` from the commit step never stages it and `sova install` writes
  it into `.git/info/exclude` (re-run `sova install` to add it to an existing project's exclude file). A human
  running `git add .claude` in a project without that entry can still commit it: move the file out of the repository.
- Rows are read as stored, with no column type coercion, so a value the ORM types cannot parse (a malformed
  datetime string) still exports. On SQLite a datetime is the stored text; on PostgreSQL datetimes are ISO strings,
  `Decimal` a string and bytes base64. `memories.embedding` (a JSON list) is decoded back to a list.
- The migration also deletes the `db.orphan_edges_swept` row the removed edge cleanup left in `project_settings`.
- Nothing re-imports the file; the downgrade recreates both tables empty. On SQLite, the pre-migration `.db.bak`
  backup also still holds the rows; on PostgreSQL the export file is the only copy.

### Conversation tables (migration 045)

`conversations` and `conversation_messages` hold the feed panel's conversation tabs (issue #1544). They are not run tables: no `TaskRun` row is written for a turn, so turns never reach the run history. `ConversationMessage.conversation_id` cascades on delete (`ondelete="CASCADE"` plus the ORM cascade), and `conversation_service.delete_conversation()` also deletes the messages explicitly so a connection without `PRAGMA foreign_keys` cannot leave orphans. `Conversation.project_dir` binds a row to the project it was opened in; the service refuses a row whose binding is another project. `ConversationMessage.cost_usd` is read by `cost_service` beside `TaskRun.total_cost_usd`. A message left `running` by a restart is failed at startup (`mark_interrupted_turns()`).

### Conversation proposals (migration 046)

`conversation_proposals` holds the actions a conversation turn proposed through `sova_propose_action` and the user's decision on each (issue #1545). One row per proposal, not a JSON list on the conversation, so a confirm or dismiss is a single-row write. `status` (`ProposalStatus`) is `pending`, `executing`, `executed`, `failed` or `dismissed`; only a conditional `UPDATE ... WHERE status = 'pending'` moves a row out of `pending`, which is what makes a confirm execute at most once. `params` holds the registry's normalized params, `preview` the `Preview.to_dict()` the card shows (replaced when a confirm finds it changed, with `notice` saying so), `outcome` a failure's server reason, `result` and `warning` what an executed action did, `decided_by` who confirmed or dismissed it (written by the claim to `executing`, so an interrupted confirm keeps it, and cleared when a confirm puts the proposal back to `pending`). `message_id` names the answer of the turn that proposed it (no foreign key: the card only uses it to place itself). `conversation_id` cascades on delete like the messages, and `delete_conversation()` deletes the proposals explicitly for the same reason: first every row not `executing`, then it refuses (rolls back, 409) if an `executing` row remains, so a confirm that won the race keeps its row and outcome.

### Codex sessions on step executions (migration 047)

`step_executions.codex_sessions` (nullable JSON, `none_as_null`) lists one entry per Codex spawn of the step attempt, written when the spawn's `thread.started` arrives: `{"session_id", "recorded", "model", "cost_source"}` (issue #1395), plus `"counted": true` once a run total holding the session's stream-billed dollars was written for an entry still unrecorded (`write_run_cost()`, issue #1394: a reconcile then writes its record but never adds those dollars again). `recorded` is the dedupe key for recovered spend: `WorkflowEngine._update_step_execution()` flips it for every spawn that delivered a terminal result (`ctx.codex_sessions_billed`, a failed turn included, since the dispatch bills it too, but only when the result reported tokens and the session id is valid: a failure event with no usage leaves the spawn to recovery), in the transaction that writes the step's own records (the engine then reconciles at once when the attempt started a spawn it never billed, `ctx.codex_sessions_started`), and `sova.ipc.codex_recovery.reconcile_codex_spawns()` flips it in the transaction that inserts a `CostRecord` read from the session's rollout file (`model_selection_reason` starts with "recovered from codex rollout"). `record_codex_session()`, `reconcile_codex_spawns()` and, for an attempt that started a Codex spawn, `_update_step_execution()` take the write lock first (`lock_codex_sessions()`: `BEGIN IMMEDIATE` on SQLite, `SELECT ... FOR UPDATE` elsewhere) and re-read the entries under it, so two concurrent sweeps write one record and a session write still in flight (it runs as a background task of the same process) is never overwritten by the step's own update. The engine waits, bounded, for the attempt's session writes (`ctx.codex_session_writes`, `settle_session_writes()`) before that update, timeout path included, and never cancels one; `mark_recorded()` adds a recorded entry for a billed spawn whose write has not landed yet, so the late write finds it and adds nothing. Every thread of a spawn whose terminal result was billed is in `ctx.codex_sessions_billed`, not only its last. A write that fails is retried (`SESSION_WRITE_ATTEMPTS`), one still pending after the bound triggers a reconcile when it lands, and a step update that failed reconciles every started spawn rather than trusting the in-memory billed set. A spawn whose rollout has no usable total keeps `recorded: false` and gets no record; the stale-run sweep retries such a finished run for `RETRY_WINDOW` (`runs_pending_recovery()`, at most `RETRY_MAX_RUNS` per sweep). NULL means the step spawned no Codex session, as on every row older than the column.

### Dismissed briefing items (migration 049)

`dismissed_items` holds the briefing items a user dismissed (issue #390), one row per `item_id` (unique index
`ix_dismissed_items_item_id`, `String(1100)`, the router's `max_length` for the id: a Google Calendar event id runs to 1024 characters behind the `gcal:` prefix). `awareness_service.dismiss_item()`
writes the row, or moves an existing row's `dismissed_at` and `expires_at` forward (a concurrent insert of the same id
that loses the unique index is retried as an update), and in the same transaction deletes
every row whose `expires_at` has passed, so the table holds about one `awareness.dismiss_expiry_days` window of
dismissals and the briefing read never writes. The whole transaction runs shielded from request cancellation. `get_briefing()` reads the unexpired ids after the provider fetch, so no
session is open across the network calls; an unreadable table hides nothing rather than failing the briefing. Each
project's database holds its own rows, so a dismissal never hides the same id in another project. Items a provider
marks `ItemCategory.DISMISSED` itself (read Gmail mail, a superseded agent run) are never written here: they are
recomputed on every fetch.

### Cost record model width (migration 048)

`cost_records.model` is `VARCHAR(255)` (issue #1426): a LiteLLM-routed ID such as an `ollama_chat/` name ran past the old 50, and on PostgreSQL that insert rolled back the step's whole write. `CostRecord._fit_model()` (`@validates("model")`) truncates anything still longer than the column and logs `cost_record.model_truncated` with the full ID, so the guard covers every writer that builds a `CostRecord` instance (`llm/cost.py`, `core/workflow.py`, `runs/db.py`, `ipc/codex_recovery.py`), not one call site; a Core `insert()`, `bulk_insert_mappings` or raw SQL write bypasses it. The upgrade widens any column narrower than 255, not only one at 50. The downgrade cuts longer rows to 50 before narrowing the column. Setting `SOVA_TEST_POSTGRES_URL` to an empty database runs the opt-in PostgreSQL migration test for 048 in `tests/test_db.py`; it builds the 047 schema from the models and stamps it, because the chain from base still runs SQLite `PRAGMA`s (001, 003).

### Schema reconciliation (migration 050)

`050_reconcile_schema_with_orm` (issue #1678) made a chain-built database match the ORM. It creates the foreign keys
`step_executions.task_run_id`, `failure_records.task_run_id`, `cost_records.task_run_id` (all to `task_runs`) and
`task_runs.lifecycle_id` (to `issue_lifecycles`), none with `ondelete`, since nothing deletes a `task_runs` row. First
it clears every row any foreign key in the model would reject, the existing keys' too, so the upgraded database passes
`PRAGMA foreign_key_check`: an orphan whose reference cannot be NULL or whose key cascades is deleted (a step
execution, failure record, output line or resource sample of a missing run), otherwise the reference is set to NULL (a
cost record's or lifecycle phase's run id, a run's lifecycle id). Such rows predate SQLite key enforcement or came from
a connection without the pragma; the production database held 50, all for one missing run. It makes 46 columns
NOT NULL after backfilling each NULL with the model's default for the column (`''`, `0`, `false`, `{}`, `[]`, `1`, `60`,
`'moderate'`, `'developer'`), `'unknown'` for `cost_records.model`, `''` for `task_assessments.reasoning`, the fixed
epoch `1970-01-01` for a missing creation time (never the upgrade time, which would sort an old feed event as the newest
and send an old queued PR to the back of the queue; on SQLite the epoch sorts where the NULL did) and the row's
`created_at` for a missing `updated_at`. Readers that age rows by these columns were checked: `budget_overrides.created_at` is audit only, and the feed retention prune (`work/feed.py`) treats an undated row as old, which is intended, since the ORM always writes the time and a NULL can only be a legacy or raw-SQL row. `output_lines.created_at` stays nullable, in the model too: a line stored
before write times were recorded has none, and the output renderer shows such a row by its log line's own clock rather
than marking it a replayed log. Each repair is
logged at WARNING with its row count (`db.migration_050.orphans_cleared`, `db.migration_050.nulls_backfilled`). It
widens `failure_records.failure_type` (50), `failure_records.resolved_by` (100) and
`task_assessments.estimated_complexity` (30) wherever they are narrower; the chain had always built them at these
widths, so the model was changed to match. On `task_runs` it adds `ix_task_runs_pr_number` and
`ix_task_runs_issue_role_status` and drops `ix_task_runs_issue` (a prefix of the composite), `ix_task_runs_workflow`
(a duplicate of `ix_task_runs_workflow_definition_id`) and `ix_task_runs_run_label` (no query filters on `run_label`).
It renames the `task_assessments` indexes a `create_all` build named `ix_assessments_issue` and
`ix_assessments_suitability` to the chain's `ix_task_assessments_issue` and `ix_task_assessments_suitability`, which the
model now uses as well.

Every step reflects the database first, so a table that needs nothing is not rebuilt, a re-run changes nothing, and a
`create_all`-built database that already has the 050 shape (the fresh-database fallback, PostgreSQL today) is left alone. One built before 050 gets the three widenings and the `task_runs` and `task_assessments` index changes, and nothing else (`test_a_create_all_database_from_before_050_is_widened_and_reindexed`). The
downgrade restores the `task_runs` indexes (not the `task_assessments` names, which were the chain's own before 050),
drops the four foreign keys (naming an unnamed one the way migration 040 does) and makes the 46 columns nullable again.
It keeps the widths, which a chain-built database already had, and the backfilled values, since nothing records which
rows were NULL; cleared orphans are not restored. On SQLite the upgrade rebuilds the 14 tables it changes in batch mode; on a copy of
a 70 MB production database it took under a second. A rebuild drops the original table, and with
`PRAGMA foreign_keys=ON` dropping `task_runs` would cascade into `output_lines`, `resource_samples` and the other
`ON DELETE CASCADE` children, so both directions raise before any change when the connection enforces foreign keys
(the pragma is a no-op inside the migration's transaction; `_run_migrations()` leaves it off, see "SQLite foreign
keys"). `TestMigration050` checks that the orphan rules name every foreign key of the 050 schema with the right action,
and that the migration refuses to run with enforcement on.

### Dropping the PR creation queue (migration 051)

`051_drop_pr_creation_queue` drops `pr_creation_queue`, unused since a pull request stopped waiting for a CodeRabbit
slot (issue #1811). Its rows are finished queue entries and are not exported: on SQLite the pre-migration backup keeps
them. PostgreSQL has no automatic backup, and the migration runs the first time this version opens the database (a
server start or a CLI command), so take a backup before upgrading if the old rows matter. The downgrade recreates the
table empty.

### Dropping the custom workflow tables (migration 052)

`052_drop_custom_workflow_tables` drops `workflow_definitions`, `command_contracts` and
`task_runs.workflow_definition_id` (issue #1815). Every `task_runs` row stays, without its link. Stored definitions
are not exported: their count and names are logged at WARNING as `db.workflow_definitions_dropped`, and on SQLite the
pre-migration backup still holds them (PostgreSQL has no automatic backup, see migration 051). Dropping the column
rebuilds `task_runs` on SQLite, so both directions refuse to run with `PRAGMA foreign_keys=ON`, as migration 050 does.
The downgrade recreates the tables and the column empty.

### Dropping the hub telemetry (migration 053)

`053_drop_telemetry_events` drops `telemetry_events` and deletes the stored `telemetry.*` and
`fleet.telemetry_window_days` settings (issue #1843). Nothing is exported: on SQLite the pre-migration backup still
holds the rows, `telemetry.hub_token` in plaintext included (PostgreSQL has no automatic backup, see migration 051).
Until a database has run it, `_read_setting_rows()` (`sova/config/db_loader.py`) leaves those keys out, so they neither
warn on a load nor show on the Settings page. The downgrade recreates the table empty and restores no setting.

## Multi-Project DB Support

`init_db_for_project()` caches per-project engines in `_engines: dict[str, tuple]` keyed by URL. `get_session(project_dir=...)` routes to the correct engine. Each project gets its own `.claude/sova.db` file.

### No project, no session

`get_session()` resolves its database from, in order, the explicit `project_dir`, the ambient project context, the
database an earlier `init_db(project_dir)` bound, and `SOVA_DATABASE_URL`. When none applies it raises
`ProjectNotResolvedError` (`sova/db/session.py`), and so does `init_db()` called with neither a `project_dir` nor the
URL: nothing opens the home-directory default (`~/.config/sova/sova.db`) any more, since it collected rows of every
project that reached it unresolved. An existing file there is left alone and no longer read; `sova db status` and
`sova db backup` still name that location. A dashboard request that resolves no project (an unknown `/p/{slug}/`)
answers 404 through `create_app()`'s handler. Work that runs outside a request (a background task, a scheduler loop)
passes `project_dir` explicitly.

### PostgreSQL: one database per project, never shared

`SOVA_DATABASE_URL` points the whole process at a single database, and the tables are not consistently scoped to a project. Some carry an indexed `project_slug` that is written and filtered (`TaskAssessmentRecord`, `OversightFinding`); `TaskRun` declares the column and its index but nothing writes it, so it stays at its `""` default and every `select(TaskRun)` runs unscoped; `CostRecord` has no such column at all. So two projects pointed at the same Postgres database would silently mix each other's runs, costs, and memory rows, and the liveness sweep would mark another machine's runs interrupted. Give each project its own database (or at minimum its own schema with a dedicated role), never a shared one. The `deploy/sova-server.service` and `deploy/com.sova.server.plist` reference templates deliberately omit a `SOVA_DATABASE_URL` example for this reason: a copy-pasted shared connection string across multiple deployed instances is exactly the failure mode this note exists to prevent. Populating and filtering `project_slug` across every query is tracked separately and out of scope for a single-project deployment.

## Config Cache

`load_config()` is synchronous and many `async def` request paths call it, so it must not build an engine on every call.

- **One database for reads and writes**: `_try_load_from_db()` derives its sync URL from `_get_database_url()` (the resolution `get_session()` uses) through `db_loader._async_to_sync_url()`: `sqlite+aiosqlite` to `sqlite`, `postgresql` and `postgresql+asyncpg` to `postgresql+psycopg`. A `SOVA_DATABASE_URL` therefore reaches both paths. Do not reimplement this mapping in the CLI or in `sova/settings/store.py`.
- **Unreadable database fails closed**: an unmapped dialect, or PostgreSQL without `psycopg`, logs one error per process (dialect or package name only, never the URL) and falls back to the environment and the defaults; it never falls back to the local SQLite file. Every config writer refuses the write via `config_db_unreadable_reason()`, because the value would not be read back (including the fleet manager's per-project `max_parallel_agents` write, which returns False): `sova config set`, `sova install` and `sova setup` (exit 1), `POST /api/settings/config` and `POST /api/setup/configure` (HTTP 422).
- **Cache**: process-wide, per resolved `project_dir`, in `sova/config/loader.py`. Each call returns a deep copy. A hit is valid while `db_loader.config_fingerprint()` is unchanged: a hash of the `SOVA_*` environment (names matched case-insensitively, as the build reads them), and for SQLite the database file's inode (a replaced file) plus a **settings stamp file** (`<db>.settings-stamp`, e.g. `.claude/sova.db.settings-stamp`, a runtime path in `RUNTIME_STATE_PATHS` that the commit step never stages). The database file and its `-wal` sidecar are deliberately not stamped: in WAL mode run output, TaskRun, StepExecution and cost writes change them several times a second, which would turn nearly every call on a busy server into a rebuild. `invalidate_config_cache(project_dir)` touches the stamp (`touch_settings_stamp`, an atomic replace so the inode changes even on a coarse-timestamp filesystem), and `_save_config_to_db_sync` touches it after a successful write, so a settings write from another process (the CLI against a running server) is caught. Every settings writer must therefore call `invalidate_config_cache(project_dir)` after its commit, in a separate process too. A writer that does not (the `sqlite3` shell) is picked up when the SQLite entry expires after `SQLITE_CONFIG_CACHE_TTL_S` (60 seconds).
- **PostgreSQL staleness**: there is no file to stamp, so an entry expires after `PG_CONFIG_CACHE_TTL_S` (5 seconds). A write from another process shows up within that window.
- **Invalidate after a committed write**: call `invalidate_config_cache(project_dir)` (no argument clears every project). Generation counters (one per project, plus a global one for the no-argument form) stop a rebuild that started before the invalidation from storing its stale result, without discarding a concurrent rebuild of another project.
- **asyncpg URL query is rewritten for the sync driver**: `_async_to_sync_url()` maps `postgresql+asyncpg` to `postgresql+psycopg`, which hands the query string to libpq. `ssl=<mode>` becomes `sslmode` (`true` is `require`, `false` is `disable`; an existing `sslmode` wins), and asyncpg-only keys (`prepared_statement_cache_size`, `prepared_statement_name_func`, `statement_cache_size`, `max_cached_statement_lifetime`, `max_cacheable_statement_size`, `command_timeout`) are dropped. An `ssl` value with no libpq equivalent (for example a path) raises `UnsupportedDatabaseError` naming the parameter, so the write guard fires.
- **Locked or unreachable database**: on a cache miss the last good entry is served with a warning. With no earlier entry the non-DB layers are served with a warning. Either result is cached as a degraded entry, whatever the fingerprint says, so an outage costs one failed read and one warning per window instead of one per call. The window starts at `DB_FAILURE_BACKOFF_S` (15 seconds, well above the 2 second `PG_CONNECT_TIMEOUT_S`, so a blackholed host blocks the calling thread for a small fraction of the outage), doubles with each consecutive failure up to `DB_FAILURE_BACKOFF_MAX_S` (120 seconds), and resets on the first successful read; an in-process invalidation clears it. An explicit `?connect_timeout=` in `SOVA_DATABASE_URL` is kept, never replaced by the default. The last good entry is served only while the `SOVA_*` environment is unchanged, and only if it actually holds DB settings (a degraded entry built from the non-DB layers is not a last good config, so a repeat failure logs `loader.db_unreachable_settings_not_applied`). A degraded entry also ends as soon as the environment changes, even inside the window, so an env override (including a corrected `SOVA_DATABASE_URL`) is never frozen out.
- **Sync bridge paths**: the sync read (`_try_load_from_db`), the plain save and the import of an old config file (`stored_row_text()`, `insert_missing_settings()`) build their engine from `_sync_url_for()` and `_engine_kwargs()`, so they follow `SOVA_DATABASE_URL`.
- **Importing an old `sova.toml`** (issue #1869): `import_legacy_config()` (`sova/config/legacy_toml.py`) is the only reader of the file and runs before the stored settings are read: from `load_config()`, and explicitly after `init_db()` where a config was loaded before the database existed (server start, each hub project, `init_project_db()` in the CLI, `sova install`) and before a route reads a row without loading the config (the supervisor queue routes, the setup scan). `insert_missing_settings()` stores the marker row (`internal.legacy_config_import`) and every value without a row in one transaction, on SQLite and PostgreSQL alike: the marker's unique key makes a second process wait and then lose. Rows under `INTERNAL_KEY_PREFIX` are bookkeeping no reader of settings returns, so a new one needs no exclusion of its own. Once the marker is stored the file is never read for values again, moved or not, and the move is not tried again: nothing tells a leftover from a file created later. A move that failed leaves its reason in `internal.legacy_config_not_moved`, so a later `sova doctor` can name it. The marker holds the project's directory: when `SOVA_DATABASE_URL` names a database whose marker names another existing directory, the import is refused instead of taken as done, since each project needs its own database. `save_setup_config()` (both setup wizards) reads the marker in the transaction that saves: a project that had such a file keeps every stored row the wizard does not set, whichever call imported it. `sova setup` only detects defaults, so there a stored row wins, and the command names the keys whose stored value it kept. A failure is a `LegacyConfigError` (a `RuntimeError` and a `ValueError`, so `CONFIG_LOAD_ERRORS` covers it), never a config without the file's values; its message names the file and the keys, never a value.
- **Tests**: `tests/conftest.py` clears the cache around every test. `tests/test_config_cache.py` also holds an AST guard: no `async def` may call the synchronous `create_engine`; read config through `load_config()` or build the engine in a sync helper.

## Test Fixtures

```python
pytestmark = pytest.mark.usefixtures("reset_db_rows")
```

Tests share one in-memory SQLite engine per pytest-xdist worker, emptied before each test by `reset_db_rows` (`tests/conftest.py`). Never build a per-test engine or write `SOVA_DATABASE_URL` through `os.environ` (full entry: docs/testing-guidelines.md, "In-Memory Database Fixture").

## Index Naming

All indexes follow the `ix_{table}_{column}` pattern: `ix_task_runs_status`, `ix_task_runs_pr_number`, `ix_assessments_project_slug`. A composite index names its columns in order (`ix_task_runs_issue_role_status`) and also serves a filter on its leading column alone, so do not add a single-column index that duplicates that prefix. The drift guard compares index names, so a model index and its migration must use the same name.
