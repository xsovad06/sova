# Agent Handoff Protocol

The handoff protocol enables agent chaining: when one agent finishes and needs human input before the next step, it writes a structured state file. The dashboard reads this file and presents actionable widgets that trigger follow-up agents.

This replaces the need for long-running agents that pause for approval. Instead, each agent is short-lived and self-contained, producing a handoff file on exit.

## Handoff File

**Location**: `.claude/agent-control/handoff.json`

**Lifecycle**:
1. Agent completes its work and writes `handoff.json`
2. Dashboard detects the file and renders action widgets
3. User clicks an action in the dashboard
4. Dashboard starts a new agent (orchestrator mode or Claude Code command)
5. New agent reads `handoff.json` for context, does its work
6. New agent overwrites `handoff.json` with its own result (or deletes it if done)

**Writes are atomic.** `write_handoff_file()` writes a hidden sibling temp file and `os.replace()`s it over the target, so the dashboard's poll sees the previous handoff or the new one, never a truncated file.

**A merge completes the handoff.** `sova handoff-summary --merged` (`record_closing_summary()`) sets the file to `completed` with no `next_actions`, because a merge does not always clear the file: a dashboard start clears its issue's handoff, or the one whose action it ran, but an Integrate run in a terminal, or started by itself on a PR with no issue, leaves the file in place. It completes the same PR's legacy `handoff.json` too, by the rule a dismissal finds that file by (`is_handoff_of()`: a `#42` issue or a `"7"` PR number matches). An issue's file that names another PR takes `details.summary` only: it keeps its `status`, `next_actions` and top-level `summary`, gets no `details.merged`, and a `--merged` or `--not-merged` run logs a warning. Every reader returns a file whose `details.merged` is true and whose status is still `awaiting_action` (an older version wrote those) as `completed`, without rewriting it.

**Unreadable files.** A handoff that cannot be used (invalid JSON, not valid UTF-8, or valid JSON that is not an object such as `[]`) never breaks a reader that lists several files: it is skipped. `GET /api/handoff` lists its path in `unreadable_handoffs`, which the dashboard renders as the red "Handoff file unreadable" sidebar banner. With `?issue=N` the list is narrowed to `handoff-N.json` and the legacy `handoff.json`; without it, it covers every file in the control directory. A file deleted between the directory listing and the read (the auto-handoff clears a handoff before it spawns the next agent) is skipped silently and never listed. Each unreadable version (keyed by mtime and size) is logged once as a `handoff_file.unreadable` warning and at debug on repeat reads, by one shared reader in `sova/ipc/handoff.py` used by both the dashboard and the pipeline. Clearing a handoff archives an unreadable file byte-for-byte before deleting it. `read_handoff_file()` raises `UnreadableHandoffError` for a file that is there but unusable, and otherwise returns None only when there is none, so the address step of a run with no PR fails, naming the file, when the reviewer's file is corrupt and the database has no findings either, instead of reporting that nothing needs fixing. An unreadable legacy `handoff.json` is the exception: when an issue is given it is treated as no handoff, because every run without an issue shares that file. The reviewer and the run's finalization read the file on a best-effort basis and go on without it.

**Only the pipeline reader skips on the schema, and the dashboard reports the difference.** The dashboard accepts any JSON object, because it also renders legacy shapes (an action keyed by `action` rather than `id`, a file with no `summary`), so a schema-invalid object stays in `handoffs` and is not in `unreadable_handoffs`. It is listed in `schema_invalid_handoffs` instead (narrowed by `?issue=N` the same way), and the sidebar banner names it as "ignored by the pipeline (invalid schema)", because the pipeline reader also validates `DashboardHandoff` and never uses such a file (`read_all_handoff_files()` skips it, `read_handoff_file()` raises as for an unreadable one), so the supervisor and the auto-handoff never act on it. The pipeline logs it under the same once-per-version rule. A dashboard read does not reset that dedup for an unchanged file, so the two readers sharing a process do not take turns re-warning. The warning carries a short `error` field (the exception type and, for a validation failure, the field names and messages) and no traceback, because a traceback frame holds the file text and a validation error holds its input values.

## Schema

```json
{
  "id": "string (UUID v4)",
  "created_at": "string (ISO 8601 timestamp)",
  "source": "string (command name that produced this handoff)",
  "issue": "string (GitHub Issue number, optional)",
  "pr_number": "integer (GitHub PR number, optional)",
  "branch": "string (git branch name, optional)",
  "status": "string (awaiting_action | completed | failed)",
  "summary": "string (human-readable description of what happened)",
  "details": {
    "actions_taken": ["string (what the agent did)"],
    "ci_status": "string (pending | passed | failed | unknown, optional)",
    "error": "string (error message if status is failed, optional)"
  },
  "next_actions": [
    {
      "id": "string (unique action identifier)",
      "label": "string (button text)",
      "description": "string (tooltip / explanation)",
      "mode": "string (agent | claude-command | shell)",
      "command": "string (command file name for claude-command mode, optional)",
      "args": {
        "key": "value (arguments passed to the command)"
      },
      "style": "string (approve | danger | neutral)"
    }
  ]
}
```

## Fields

### Top-Level

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Unique identifier for this handoff (UUID v4) |
| `created_at` | string | yes | ISO 8601 timestamp of when the handoff was created |
| `source` | string | yes | Name of the command/mode that produced this handoff |
| `issue` | string | no | GitHub Issue number (e.g., `#42`) |
| `pr_number` | integer | no | GitHub PR number |
| `branch` | string | no | Git branch name |
| `status` | string | yes | One of: `awaiting_action`, `completed`, `failed` |
| `summary` | string | yes | Human-readable summary of what happened |
| `details` | object | yes | Structured details about the agent's work |
| `next_actions` | array | yes | Available follow-up actions (empty if `completed`) |

### `details` Object

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `actions_taken` | array | yes | List of actions the agent performed |
| `ci_status` | string | no | CI check status if relevant |
| `error` | string | no | Error message if status is `failed` |

### `next_actions` Array Items

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `id` | string | yes | Unique identifier for this action |
| `label` | string | yes | Short label for the button |
| `description` | string | yes | Longer explanation shown as tooltip |
| `mode` | string | yes | Execution mode (see below) |
| `command` | string | no | Command file name (for `claude-command` mode) |
| `args` | object | yes | Arguments passed to the command |
| `style` | string | yes | Visual style: `approve` (green), `danger` (red), `neutral` (gray) |

### Execution Modes

| Mode | Runs | Description |
|------|------|-------------|
| `agent` | `sova run --<mode> <args>` | Delegates to the SOVA workflow engine |
| `claude-command` | `claude -p "<command contents>"` | Runs a Claude Code command file directly |
| `shell` | Raw shell command | For simple operations (e.g., `gh pr merge`) |

## Style Mapping

The `style` field controls how the button appears in the dashboard:

| Style | Color | Usage |
|-------|-------|-------|
| `approve` | Green | Positive actions (merge, approve, proceed) |
| `danger` | Red | Destructive or irreversible actions (abort, close, force-push) |
| `neutral` | Gray | Informational or wait actions (wait for CI, skip) |

## Example: integrate-pr Handoff

After `integrate-pr` rebases, pushes, and waits for CI:

```json
{
  "id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "created_at": "2026-04-16T14:30:00Z",
  "source": "integrate-pr",
  "issue": "#42",
  "pr_number": 15,
  "branch": "feat/add-caching",
  "status": "awaiting_action",
  "summary": "Rebased PR #15 onto main, pushed, and CI passed. Ready to merge.",
  "details": {
    "actions_taken": [
      "Pulled latest main",
      "Rebased feat/add-caching onto main (no conflicts)",
      "Force-pushed with lease",
      "CI checks passed"
    ],
    "ci_status": "passed"
  },
  "next_actions": [
    {
      "id": "merge-now",
      "label": "Merge PR",
      "description": "Verify, merge PR #15 and run post-merge cleanup",
      "mode": "claude-command",
      "command": "integrate-pr",
      "args": {"pr": 15, "issue": "#42"},
      "style": "approve"
    },
    {
      "id": "abort",
      "label": "Abort",
      "description": "Cancel this workflow (no changes made)",
      "mode": "shell",
      "command": "echo",
      "args": {"message": "Workflow cancelled by user"},
      "style": "danger"
    }
  ]
}
```

## Example: integrate-pr Completion

After `integrate-pr` finishes:

```json
{
  "id": "f9e8d7c6-b5a4-3210-fedc-ba0987654321",
  "created_at": "2026-04-16T14:35:00Z",
  "source": "integrate-pr",
  "issue": "#42",
  "pr_number": 15,
  "branch": "feat/add-caching",
  "status": "completed",
  "summary": "PR #15 merged and cleaned up.",
  "details": {
    "actions_taken": [
      "Squash-merged PR #15",
      "Deleted remote branch feat/add-caching",
      "Deleted local branch"
    ]
  },
  "next_actions": []
}
```

## Integration with Checkpoint System

The handoff protocol is complementary to the existing checkpoint/request system:

- **Checkpoints** (`request.json` / `response.json`): Used by the orchestrator during a running session. The agent pauses and waits for a response. Synchronous within a single agent run.
- **Handoffs** (`handoff.json`): Used between agent runs. One agent finishes, writes what to do next, and a new agent picks it up. Asynchronous across multiple agent runs.

Both are rendered in the dashboard's control page. Checkpoints appear as modal dialogs (interrupt flow), handoffs appear as persistent action panels (suggest next steps).

## A2A Protocol Interop

SOVA implements Phase 1 of the [A2A (Agent-to-Agent) protocol](https://github.com/google/A2A) as a read-only interoperability layer on top of the internal handoff system. When enabled (`a2a.enabled = true` in SOVA config), external agents can discover SOVA's capabilities, query task status, and cancel running tasks. Task submission (`POST /a2a/tasks/send`) and handoff migration to A2A transport are planned for future phases.

### Relationship to Internal Handoff

The A2A layer is a facade. The internal handoff system (file + DB) remains the execution engine. A2A Phase 1 provides:

- **Discovery**: `GET /.well-known/agent.json` returns a composite Agent Card listing all SOVA roles as A2A skills. Per-role cards are available at `GET /a2a/{role}/agent.json`.
- **Status queries**: `GET /a2a/tasks/{id}` translates `TaskRun` records to A2A task format
- **State mapping**: SOVA's 19 task states map to A2A's 5 states (submitted, working, completed, failed, canceled), with the granular SOVA state preserved in task metadata
- **Task cancellation**: `POST /a2a/tasks/{id}/cancel` stops running agents and marks tasks as rejected

### A2A Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/.well-known/agent.json` | Composite A2A Agent Card (all roles) |
| GET | `/a2a/{role}/agent.json` | Per-role A2A Agent Card |
| GET | `/a2a/tasks` | List recent tasks in A2A format (paginated) |
| GET | `/a2a/tasks/{task_id}` | Get a single task's status and artifacts |
| POST | `/a2a/tasks/{task_id}/cancel` | Cancel a running task |

These paths are for a single-project server. A multi-project server serves every `/a2a/...` route under the
project's prefix instead (`/p/{slug}/a2a/tasks`, and so on), so each read and cancel acts on that project's
database, and a role card there ends its `url` with `/p/{slug}` (appended to `a2a.endpoint_base` too, when set); only
`/.well-known/agent.json` stays at the root, as the A2A spec requires.

### Configuration

```toml
[a2a]
enabled = false          # Disabled by default (security)
endpoint_base = ""       # Auto-detected from request URL if empty
```

### External Agent Integration

External agents interacting with SOVA should:

1. Discover SOVA via `GET /.well-known/agent.json`
2. Query task status via `GET /a2a/tasks/{task_id}` (task IDs follow the `sova-run-{N}` pattern)
3. Read the `metadata.sova_status` field for granular state beyond A2A's 5-state model
4. Access handoff data via the `artifacts` array when the task is completed
