# Server Management

SOVA can run as an always-on service (dashboard + scheduler daemon):

```bash
# Start the server
sova server start --host 127.0.0.1 --port 8111

# Restart the server
sova server restart

# Stop the server
sova server stop

# Check server status
sova server status

# View activity summary
sova server digest --hours 24

# Install as system service (systemd on Linux, launchd on macOS)
sova server install-service --type systemd --project /path/to/project

# Or install the multi-project hub (every registered project), started from a fixed working directory
sova server install-service --type launchd --multi [--workdir ~/sova-hub]
```

After installing as a service:

```bash
# systemd
systemctl --user enable sova-server
systemctl --user start sova-server
systemctl --user status sova-server

# launchd
launchctl load ~/Library/LaunchAgents/com.sova.server.plist
launchctl start com.sova.server
launchctl list | grep sova
```

The generated plist sets `PATH` to the directories of `sova`, `claude`, `gh`, `git`, `codex`, `terminal-notifier` and `uvx` as found at install time, then launchd's default (`/usr/bin:/bin:/usr/sbin:/sbin`, which has none of the first three); re-run `install-service --force` after moving one. For a Mac left on to run SOVA unattended (sleep settings, login and FileVault, what happens to agents across restarts and reboots, phone access), see [Always-On Mac Setup](always-on-mac-setup.md).

The systemd unit is a user unit (`systemctl --user`) and lists the resolved project
directory in `ReadWritePaths`, since agents write `{project}/.git` as well as
`{project}/.claude`; `~/.claude.json` and `~/.codex` are listed with a leading `-`
(the CLIs' own state, optional on a host without one). A project path containing
whitespace is refused: systemd splits those directives on whitespace, so adapt
`deploy/sova-server.service` by hand instead. The unit is `Type=notify` with
`WatchdogSec=60`: the server sends `READY=1` once startup recovery has finished and uvicorn has bound the port, then pings
the watchdog every 15s on a fixed schedule while the event loop answers (stdlib `sd_notify`, a no-op off
systemd), so a wedged server is restarted by systemd (`WatchdogSignal=SIGTERM`, no core dump). The ping is
deliberately not gated on `/api/health` staying 200 or on the database probe: a tracker outage, an expired
token or an unreachable database turns that `degraded` (HTTP 503), and a restart cannot fix any of them.

**Restarts keep agents running.** Agents run in their own session with output
redirected to `.claude/agent-output/<run_id>.stdout`, and the unit sets
`KillMode=process`, so `systemctl --user restart sova-server` stops only the server.
On startup the new server adopts each live agent it launched (PID alive and process
creation time matching the run's `started_at`) and keeps managing it; output capture
resumes from the end of the agent's `.stdout` file, so what the agent wrote while no
server was running stays in that file rather than in the dashboard log. Adoption is a
claim held with a lock file (`.claude/agent-output/<run_id>.adopt.lock`), so two servers on
one project database cannot both manage, finalize and hand off the same run. It only reads
the agent's worktree and never repairs or recreates it. A dead PID is recorded from what the
run left behind (a PR handoff, or for a command run the final `result` line in its `.stdout`:
`done` or `failed`, else `interrupted`); a live PID that is not the run's process (PID reuse)
is marked `interrupted`. Neither is ever signalled. An adopted agent's exit code is not available, so it is derived from the run's
status, its handoff or the final `result` line in its `.stdout`; when none of them says
how it ended, the run is recorded `interrupted` rather than `failed`. The previous server's pre-run baseline is gone, so an adopted
`address-pr`, `rearrange-commits` or `integrate-pr` run is not diff-guarded (no silent-revert or pin-downgrade
check; `adopt.diff_guard_baseline_unavailable` is logged). An `address-pr` command without its pre-run PR head
baseline is recorded as interrupted rather than being accepted from a synchronized branch or output text.
Set `recovery.kill_orphans = true` to kill identity-matched orphans at
startup instead. Agents are left running only when a service manager runs the server
(systemd, or the launchd plist): because of `KillMode=process`, `systemctl --user stop` also
leaves agents running until the next start adopts them, so stop them from the dashboard first,
or kill them by hand. An interactive `sova server start` or `sova dashboard` (Ctrl+C) still
stops its agents on shutdown.

*Unverified on Linux:* the Claude CLI rewrites `~/.claude.json` by
writing a temp file and renaming it over the original. A single-file read-write bind
mount may not allow that rename, and sibling files at the home root (backups, locks)
stay read-only under `ProtectHome=read-only`. If agents cannot save state under the
unit, relax `ProtectHome` for it.

On macOS, `install-service --type launchd` also writes
`~/.config/sova/sova-server.newsyslog.conf` and prints a `sudo cp` command for it:
launchd never rotates its own `StandardOutPath`/`StandardErrorPath`, and newsyslog is
what does. It holds those descriptors open for the life of the process, so each entry
sends SIGHUP to the server's PID after rotation. The server reopens the files named by
`SOVA_SERVER_LOG` and `SOVA_SERVER_ERR_LOG` (set in the generated plist) in place: no
restart, so running agents are undisturbed. The server takes over SIGHUP only when
one of those variables is set (a service manager owns the log files); an interactive
`sova server start` keeps the default, so closing its terminal still stops it. When
stdout is a terminal, the reopen is skipped with a log line. SIGHUP is ignored while the
server is starting or stopping, so a rotation in that window is skipped, never fatal. SOVA's own
`.claude/sova.log` is rotated in-process and needs none of this.

**Health monitoring**: The server exposes health and digest endpoints for external monitoring:
- `GET /api/health`: `status` (`ok` or `degraded`), `database` (`ok` or `unreachable`, a probe bounded to 2s), uptime, scheduler state, active agent count, package version and git SHA. Answers HTTP 503 (same JSON body) when `degraded`: the watch loop's last completed scan is older than three times `watch.interval_idle` while no task is in flight, the scheduler is enabled on a single-project server and its watch loop crashed or is still missing 30s after it was started, or the database probe failed. On the multi-project hub, `databases` holds one probe per registered project (a removed project directory, or one with no `.claude/`, is `unreachable` without a probe), `database` is `ok` only when every one is (and with no project registered), and `registry` is `unreadable`, making it `degraded`, when the registry file cannot be read. The hub also reports its background daemons and is `degraded` while one of them is stalled (see "Hub daemons" below). `code_sha` (full HEAD when the server started), `checkout_sha` (full HEAD now, read from `.git` and cached for 5s) and `restart_required` (both known and different) report a server running older code than its checkout; it never changes `status` or the HTTP code (an external probe must not restart a working server because of a pull), and every dashboard page shows a restart banner while it is true. While it is true the server also holds every automatic start (the supervisor and the watch loop, refused with `code: restart_required`; an automatic handoff is left on its issue as a manual action) and sends one `needs_human` notification per server process (`sova/runs/restart_hold.py`); a person's start (a resume they asked for included) still goes ahead; a forced automatic start and an automatic resume (network self-healing) are held too. A restart ends the hold. `push` reports each project's ntfy delivery in one shape in both modes, `{"projects": {name: {configured, last_success_at, last_failure_at, consecutive_failures}}}` (keyed by slug on the hub, by directory name on a single-project server; `configured` is null when that project's config does not load; docs/notifications.md), bounded to 2s like the database probe (on a timeout it answers the last report with `"stale": true` added, `{"projects": {}, "stale": true}` when there is none yet; a fresh report has no `stale` key; an unreadable registry reports `{"projects": {}}`); it never changes `status`. An `ImportError` escaping any route answers 503 with a detail telling the operator to restart.
- `GET /api/scheduler/health`: uptime, scan count, error count, agent slots, DB status
- `GET /api/scheduler/digest?hours=24`: tasks completed/failed, cost summary

**Hub daemons**: on the multi-project hub, `GET /api/health` lists every periodic daemon, whether it runs or not:

```json
{
  "projects": {
    "my-project": {
      "daemons": {
        "supervisor": {"state": "ok", "last_cycle_at": "2026-12-28T10:15:04.120000+00:00", "interval_s": 120},
        "pr_monitor": {"state": "off", "last_cycle_at": null, "interval_s": 120}
      }
    }
  },
  "hub_daemons": {
    "recovery": {"state": "starting", "last_cycle_at": null, "interval_s": 300}
  }
}
```

- `projects` is keyed by slug. Its daemons are `supervisor`, `pr_monitor`, `merge_queue_monitor`, `review_requests` (posts CodeRabbit requests when a slot is free) and `watchdog`, each from that project's own settings. `hub_daemons` holds the ones that exist once for the whole hub: `liveness_sweep`, `recovery` (stale-run recovery and the daily backup and cleanups, for every project) and `oversight` (from the directory the hub was started in). A single-project server reports neither key.
- `last_cycle_at` is the end of the last successful cycle (UTC), null before the first. A failed cycle does not move it; a cycle that finds nothing to do, or skips its work because of the GitHub rate limit, does. A merge queue check whose result could not be saved to the database counts as failed. `interval_s` is the interval the daemon runs at.

| State | Meaning | Makes `status` `degraded` |
|---|---|---|
| `ok` | The last successful cycle is recent enough | No |
| `starting` | No successful cycle yet, and still within the allowed time since it was registered | No |
| `stalled` | It should run, but its task has exited, its start failed, or no cycle succeeded within the allowed time | Yes |
| `off` | Turned off in the settings, or stopped with `POST /supervisor/stop` | No |

The allowed time is three intervals, and never less than 300 seconds, so a slow cycle or a short GitHub outage does not count as a stall. A supervisor cycle that calls the planner (`supervisor.llm_planning`) or runs a rebase itself (`supervisor.auto_rebase` without `supervisor.require_approval`) gets that work's own time limit plus 300 seconds instead, when that is later. A supervisor cycle that fails is retried after one interval, and each further failure in a row doubles the wait (up to 10 minutes), so one failed cycle normally fits in the allowed time and several in a row do not. A long cycle that fails inside its own time limit gets one more allowed time (from the failure) for the retry, which itself gets no long allowance. Only a successful cycle ends a stall: a new attempt, however long it may take, leaves the daemon `stalled` until it succeeds. Health only reports a stall: nothing restarts the daemon. Look for its warnings in `.claude/sova.log`, then restart the hub.

A daemon's switch is read where the daemon itself reads it. The supervisor and oversight follow a change saved in the dashboard at once, and one made with `sova config set` at their next cycle, if their loop is running. Enabling the CodeRabbit quota in the dashboard starts `review_requests` at once; for the other daemons, and for turning `review_requests` off, the state follows the settings the hub started with until it restarts. When a project's settings could not be read at startup, all its daemons count as on, so the ones that did not start show as `stalled`. A project registered while the hub runs has an empty `daemons` map until a restart (unless its supervisor or review request loop is started from its settings), and one unregistered since is not listed.

**Reading the terminal**: `sova server start` and `sova dashboard` print one plain sentence per thing that happened, with the local time and, on a hub, the project:

```text
14:20:18  sova                     Review started: PR #1875 (run 2942)
14:24:41  sova                     Review finished: PR #1875, 12 findings, $1.45 (run 2942).
14:29:16  sova              FAILED Address review failed: PR #1875 (run 2944). address-pr completed without pushing changes.
14:51:50  web-shop          WARN   Planner: OpenAI gives no access to gpt-6.2-sol. The supervisor follows its fixed rules meanwhile.
                                   Fix: check the key's budget and allowed models at OpenAI, or choose another model in Settings, Models.
15:52:01  web-shop          WARN   Planner: same problem, 5 more times since 14:51
```

- Routine checks are left out; a warning or error is shown unless another line already told the same failure, and `.claude/sova.log` holds every one. `--verbose` (`-v`) shows every event, with tracebacks.
- A problem that repeats is told once an hour per project, with a count. One that was solved and comes back is told at once.
- A line that belongs to no project says `server`.
- `.claude/sova.log` keeps every event, one JSON object per line, with its `project` and, for an agent run, its `run_id`: `grep '"run_id": 2944' .claude/sova.log`. The same traceback is written in full once an hour; later records carry its last line and `traceback_logged_at`, the time of the full one.
- A service's log file (launchd, systemd) gets the same lines with the date and without colours. A `sova run` keeps structlog's `key=value` lines, which the run page parses.

**Log rotation**: The server and every `sova run` write `.claude/sova.log`, but only one process rotates it at a time (10 MB max, 5 backups by default). The server is its rotation owner (the only `setup_logging(rotate=True)` caller, guarded by a test): it rotates only while it holds `.claude/sova.log.rotate.lock`, which it keeps for its lifetime. A server that starts while another process still holds the lock (the previous server during a restart) appends and retries without waiting, taking over rotation once the lock is free. Every other writer appends without rotating and reopens the file after it was rolled over (`setup_logging()`'s default, a `WatchedFileHandler`), so concurrent processes never rename the file under one another. Without `fcntl` (non-POSIX) there is no lock: the server rotates alone and other writers never do. With no server running for the project (a standalone `sova run`, or a hub serving other projects), each `sova run` rolls an oversized file over once at its start, only while it can take that lock, so the limits still bound the file. The server reads the two settings at startup, so a change takes effect on the next restart. Configure via:

```toml
[server]
log_max_bytes = 10485760    # 10 MB
log_backup_count = 5
```

## Upgrading and Rolling Back

Run the server from a checkout (or a virtualenv) of its own, not the checkout you develop in: every `git pull`
or branch switch there changes the code under a running server, and it then runs older code than its checkout
(`restart_required` above) until it restarts.

To upgrade:

1. `git fetch && git checkout <release tag or main>` (or `git pull`) in the server's checkout.
2. `make sync` installs the dependency versions the new release locks. `sova doctor` fails, rather than warns,
   when an installed core dependency is below the floor `pyproject.toml` declares.
3. Restart the server: `sova server restart` (or `systemctl --user restart sova-server`). Its first start runs the
   new migrations. Before any DDL it writes a pre-migration backup, `.claude/sova.db.bak`, keyed by the stored
   revision: a start that fails and is retried keeps that copy instead of rotating it out, even when the failed
   attempt applied some of its steps and moved the stored revision, and any other start moves the earlier copy to
   `sova.db.bak.1`. `sova db backup` writes its own
   `sova.db.manual` slots and never touches these.
4. Check `sova server status` and `GET /api/health` (`restart_required` is false again).

To roll back a release whose migration broke something:

1. Stop the server: `sova server stop`.
2. Check out the older release and `make sync`.
3. Restore the backup taken before the migration: `sova db restore .claude/sova.db.bak` (or a daily backup
   older than the upgrade). Rows written since then stay in `sova.db.pre-restore`.
4. Start the server.

Starting older code against a database a newer release migrated fails before any backup is written, naming the
stored revision, this code's newest one and the restore command, because this code cannot downgrade the schema.
Full detail: [database-guidelines.md](database-guidelines.md), "Daily backups and `sova db restore`".
