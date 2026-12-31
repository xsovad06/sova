# Integration Guidelines

Patterns for integrating with external services in the SOVA codebase.

## Subprocess Execution

All external process calls go through `sova/utils/shell.py`. Never use `subprocess` directly.

| Function | Behavior | Use when |
|----------|----------|----------|
| `run(*args, env=, timeout=)` | Returns `ShellResult`, never raises | Caller checks `.success` |
| `run_checked(*args)` | Raises `RuntimeError` on non-zero exit | Failure is always fatal |

- Uses `asyncio.create_subprocess_exec` (no shell expansion, no injection risk)
- Default timeout: 300s. Kills the process and returns `ShellResult(returncode=-1)`
- Output decoded with `errors="replace"` for non-UTF-8 safety
- Stderr truncated to 200 chars in log messages
- Pass credentials via `env=` dict, never as CLI arguments

## GitHub (gh CLI)

### Credential Injection

`sova/utils/gh.py:resolve_gh_env()` is the single auth entry point:

```python
env = await resolve_gh_env(github_user)  # {**os.environ, "GH_TOKEN": token}
await run("gh", "pr", "view", ..., env=env)
```

The GitHub adapter centralizes this in a private `_gh()` method so every call inherits correct auth.

### Gotchas

- **Never run `gh auth switch` from code or an agent**: it changes the active account for every session and project on the machine, and a set `GH_TOKEN` still wins over it. Instead, pass the token per call with `resolve_gh_env()`
- **An empty `GH_TOKEN` counts as unset**: `gh` falls back to the active account, so a shell line that sets it from `gh auth token` must stop when that command fails
- **`gh pr create` returns plain text (URL), not JSON**: parse PR number from the URL path
- **`gh pr edit --title/--body` requires `read:org`/`read:discussion` scope, even for a title-only edit**: `gh pr edit` resolves suggested reviewers/labels via a GraphQL query that touches organization fields regardless of which flags you pass, so it fails the same way whether you edit title, body, or both together. The error text varies by `gh` version: sometimes the short `missing required scopes [read:org]`, sometimes a longer per-field GraphQL error naming `login`/`name`/`slug` fields and the scopes each requires. Either way, the fix is the same: use the REST API instead. `gh api -X PATCH repos/<owner>/<repo>/pulls/<number> -f title="..."` needs only `repo` scope. For the body, `-F body=@<file>` reads the value directly from a file (`-F`, capital, not `-f`) and handles multi-line markdown without any quoting or a separate `--input file.json` JSON wrapper: `gh api repos/<owner>/<repo>/pulls/<number> -X PATCH -F body=@/tmp/pr-body.md`. Combine title and body in one call by passing both flags together, or split into two calls if that is simpler to script.
- **`gh pr merge --admin` does not bypass a ruleset**: only a repository admin can change the ruleset, and must put it back afterwards
- **A body edited in GitHub's web editor has CRLF line ends**: end a line-anchored pattern with `[ \t\r]*$`, or it silently matches nothing

### Very Large PR Diffs

GitHub answers `gh pr diff` with HTTP 406 and the error code `too_large` above 20,000 diff lines (context lines count) or 300 files, `--name-only` included. `get_pr_diff()` and `get_pr_files()` (`sova/git/pr.py`) raise `PRDiffTooLargeError` for that answer only, told by the status and the code rather than the wording; it is a `RuntimeError`, so a caller that does not care sees an ordinary failure.

On that error alone the reviewer takes both the patch and the file list from local git (`read_local_pr_diff()`, `sova/git/diff.py`):

- It fetches `refs/pull/<N>/head` and the PR's own base branch from `origin`, then diffs the merge base against the head SHA the run already holds, checked by its SHA. Only `refs/remotes/origin/<base>` moves: `FETCH_HEAD` is neither written nor read, since agents share one repository.
- A fetch that fails twice (another agent's fetch may hold the same ref; one that timed out is not retried), an unknown or absent head, a missing merge base, a failing `git diff` and an empty result each fail the run with "GitHub refused the diff ... as too large and the local copy could not be read". An older `origin/<base>` is never used instead: it could show other people's changes.
- The log tells such a review from a normal one: `reviewer.diff_read_from_local_git`, or `reviewer.local_diff_failed` with the failure state.
- The diff is split and budgeted like any other, so expect many parts (about 20 for 2 MB). The "pull request files" API is no substitute: it leaves out the patch of a large file.

### PR Reviews vs Comments

| Method | API | Result |
|--------|-----|--------|
| `post_pr_comment()` | `gh pr comment` | Conversation-level comment in timeline |
| `post_pr_review()` | `gh api repos/{repo}/pulls/{pr}/reviews` | Formal review with inline code comments |

`post_pr_review()` sends JSON via stdin (`--input -`). If inline comments fail (422), retries body-only. GitHub returns 422 for `APPROVE`/`REQUEST_CHANGES` on own PRs; fall back to `event=COMMENT`.

**Before and after a review**:

- Reviewers judge the issue's wording literally, so put a departure from an acceptance criterion that the owner approved into the issue text before the review, and name it in the PR body.
- A posted `revise` review makes a running server start its own address run in the PR's worktree. Check `sova status` before editing there, and fetch before pushing.
- Read the PR body again after an address run: `refresh_pr_body` rewrites it from at most `commit.pr_body_diff_cap` characters of the diff.

**SOVA's review markers**: hidden comments in a review body SOVA's own login posted (`sova/utils/review_markers.py`); a marker from any other login is ignored, and an older marker without the optional parts still parses.

| Marker | Meaning |
|--------|---------|
| `sova-review: <verdict> sha=<head>` | The verdict and the commit it reviewed |
| `sova-review-incomplete` | Part of the diff was not reviewed |
| `sova-review-partial` | Files went unread, whatever else blocks: no re-review takes this commit as reviewed |
| `sova-review-advisory: <N>` | An approval that recorded N advisory findings, which `review.final_fix_pass` sends to one address cycle |
| `sova-addressed: sha=<head>` | One completed address cycle |
| `sova-addressed-lines: <N>` | Under it, how much of the PR's own patch the cycle changed; left out when that could not be read or the round left work open, so neither is taken for a small pass |

### GraphQL

Used for Projects V2 board operations via `gh api graphql -f query=...`. Board metadata is cached in `_board_meta` to avoid repeated fetches.

### JSON Parsing

Always wrap `json.loads(result.stdout)` in `try/except (json.JSONDecodeError, TypeError)`. The `TypeError` handles `None` stdout from edge cases.

## Jira Cloud

`sova/adapters/jira.py` uses `httpx.AsyncClient` with Basic auth (base64 `email:api_token`). Lazily initialized.

- **JQL sanitization**: `_sanitize_jql_value()` strips `"`, `\`, and control chars
- **ADF format**: comments use Atlassian Document Format JSON, not plain text
- **State via labels**: same `agent:` label pattern as GitHub, with priority chain
- **PR operations are no-ops**: `post_pr_comment`, `post_pr_review`, `get_pr_reviews` log and return empty

For setup instructions, JQL filter recipes, and status mapping configuration, see [JIRA Configuration Guide](jira-configuration-guide.md).

### Atlassian MCP sidecar (Confluence + enhanced Jira)

`mcp.atlassian.*` (`AtlassianMCPConfig` in `sova/config/models.py`) configures [mcp-atlassian](https://github.com/sooperset/mcp-atlassian) as an opt-in MCP sidecar server for the Claude Code CLI, separate from the `TaskAdapter` used for issue state transitions. It gives agents read access to Confluence pages and richer Jira queries during research/development, not a replacement for the Jira adapter's workflow-level operations.

- `mcp.atlassian.enabled` (default `False`): opt-in per project
- `auth_type`: `"pat"` (on-prem Personal Access Token, e.g. a self-hosted `jira.example.com`) or `"api_token"` (Cloud, paired with `email`)
- `read_only` (default `True`): mcp-atlassian's `READ_ONLY_MODE` env var; writes still go through the `TaskAdapter`
- `toolsets` (default `["default"]`): mcp-atlassian's `TOOLSETS` env var; unrecognized names are silently ignored by the sidecar, so stick to documented toolset names (e.g. `default`, `all`, `jira_agile`)
- `sova/utils/mcp_config.py:build_atlassian_mcp_server_config()` builds the server entry (`uvx mcp-atlassian` plus auth env vars); `sova/cli/commands/project.py:_configure_atlassian_mcp()` writes it during `sova install` when enabled, mirroring the existing PatternFly MCP auto-configuration
- **The entry goes in `<project>/.mcp.json`, not `.claude/settings.json`**: the Claude Code CLI reads project-scope MCP servers only from `.mcp.json` and ignores an `mcpServers` key inside settings.json, so a server written there is silently never started. `.mcp.json` is resolved by walking up from the working directory, so a session in `.claude/worktrees/{id}` inherits the project's servers
- Servers declared in `.mcp.json` stay pending until approved, and a headless agent never sees the approval prompt, so `set_project_mcp_approval()` also adds the server name to `enabledMcpjsonServers` in `.claude/settings.json`
- Injection is an upsert, not add-only: a changed config (rotated token, new URL, different toolsets) is rewritten on the next `sova install`, and an unchanged one is left alone
- Credentials: with `mcp.atlassian.token` set, the literal token lands in `.mcp.json` and the file is restricted to mode 600 (a warning says so, since `.mcp.json` is conventionally committed). Leave the token empty and export `SOVA_MCP_ATLASSIAN_TOKEN` instead to emit a `${SOVA_MCP_ATLASSIAN_TOKEN}` placeholder that the CLI expands at launch, keeping the secret off disk
- `atlassian_config_problems()` gates injection: an enabled sidecar with no URL, no credential, a non-HTTPS `jira_url`/`confluence_url` (the PAT or API token travels alongside the URL), or `auth_type = "api_token"` without an `email` is skipped with the missing/invalid keys listed, instead of writing an entry that cannot start
- **SOVA's own agents do not read `.mcp.json`** (`--strict-mcp-config`, #1766): `agent_mcp_config()` passes the sidecar with `--mcp-config` straight from the settings, under the same `atlassian_config_problems()` gate, with the token as a placeholder on the command line and its value in the agent's environment. With `agent.inherit_mcp_servers` on they read `.mcp.json` like any session
- Enabling the sidecar in the dashboard or with `sova config set` does not write the `.mcp.json` entry on its own: re-run `sova install` (or `sova install --update`) to propagate the change
- Disabling the sidecar, or leaving it enabled with an invalid config, removes any previously written `.mcp.json` entry and revokes its `enabledMcpjsonServers` approval on the next `sova install`, so a stale sidecar (and any embedded token) does not linger
- Graceful degradation is inherent to the MCP sidecar model: if the server fails to start or auth fails, the Claude CLI simply has no Confluence/Jira tools available that turn; no SOVA-side fallback code is needed

## SonarCloud and CodeRabbit

`sova/adapters/external_reviews.py` fetches findings from both services.

- **SonarCloud**: `curl` via `run()` with Bearer `SONAR_TOKEN` from env. Proceeds without auth for public projects.
- **CodeRabbit**: `gh api graphql` via `run()`. Filters threads by bot author, skips resolved.
- `fetch_sonarcloud_issues()` returns `None` on a failed request so a caller can tell "unreadable" from "no issues"; the CodeRabbit fetch returns an empty result on any failure
- `fetch_sonarcloud_coverage_issues()` returns `None` when the measures request failed, and a report whose `coverage_pct` is `None` when SonarCloud answered without a `new_coverage` figure (a PR with nothing to cover) or with one that is not a percentage: unknown, never 0%, and no test-writing prompt
- **When they are read**: `address_external_findings` reads both before `monitor_ci`, unless `external_reviews.batch_fixes` leaves them to the fixes after CI (`monitor_ci`'s fixes of a red head, which leave their threads open, and `address_sonarcloud_findings`' fix of a green one) to share their push (never with `ci.max_fix_attempts` 0); `address_sonarcloud_findings` reads SonarCloud again once CI has passed (SonarCloud analyses only a green PR), in both the developer and address-review pipelines, and skips itself unless SonarCloud is enabled, listed in `external_reviews.tools` and has a `project_key` (full entry: docs/architecture-deep-dive.md, "SonarCloud findings are read again after CI passes")
- **After a flaky CI job is rerun green, rerun the SonarCloud run that the passing CI started**, not the old red one: that one replays the event that triggered it.
- `_fetch_coderabbit_threads()` condenses each comment with `condense_coderabbit_comment()` (drops badge markup, HTML comments and the collapsed script-log, learnings and agent-prompt sections; keeps the title, explanation and suggested fix), then caps it at 4000 chars via `trim_payload(keep="head")`. `parse_coderabbit_severity()` reads CodeRabbit's own rating (Critical, Major, Minor, Trivial) from the condensed comment's first non-empty line, into `ExternalFinding.severity` and, through `CODERABBIT_SEVERITY_SCORES`, the 9/6/3/2 score address-review shows; an unrated comment stays MAJOR (6) and logs `external_reviews.coderabbit_severity_unknown`. The re-review prompt shows each addressed finding capped at 500 chars (`_format_addressed_findings()`)

## Address Decisions Pilot

Every address route applies the agent's per-finding decision (`fixed`, `already_fixed`, `declined`, `needs_input`) through `apply_dispositions()` in `sova/adapters/review_threads.py`: `sova finish-address` for the `/address-pr` command, and `resolve_review_threads` for the native address-review pipeline (full entry: docs/architecture-deep-dive.md, "The pipeline closes a finding only on the agent's own verified decision"). Which route runs depends on the entry point and the runtime:

| Entry point | `agent.runtime = "claude-code"` | `agent.runtime = "codex"` |
|---|---|---|
| Dashboard Address PR action | `/address-pr` command | native pipeline (`AddressReviewStep` through `dispatch_prompt()`) |
| `sova address-pr <pr>` (CLI) | `/address-pr` command | `/address-pr` command |
| Autonomous address-review run (handoff chain, `sova run`) | native pipeline | native pipeline |

Both routes apply one verification rule (`claim_pending_reason()`): a `fixed` or `already_fixed` decision must cite a file, test or commit as evidence, and a claim edited or a thread answered after the agent decided stays open for re-assessment. A `needs_input` decision's question is posted whole on its thread, which stays open, and the PR then waits for the operator (full entry: docs/architecture-deep-dive.md, "A PR whose address cycle left findings for the operator waits for their decision, not for another cycle"). `sova finish-address --list` records each finding's fingerprints in the checkout's git dir for phase 1 to check, as the pipeline checks the fingerprints its decisions carry.

Automated tests replay sanitized captures of project-kessel/insights-rbac #3659 and #3688 (`tests/fixtures/review_findings/`) and never write to those PRs. The live pilot below is a separate rollout step, run only with the PR owner's authorization:

1. **Read-only comparison, both PRs**: run `sova finish-address <pr> --list -p <project>` for #3659 and #3688 and check that it lists the same refs the replay test expects, and that no new finding is unaccounted for. Nothing is written.
2. **One authorized run per PR, one per runtime**: address #3659 with `agent.runtime = "claude-code"` (`/address-pr 3659`) and #3688 with `agent.runtime = "codex"` (the dashboard's Address PR action, which runs the native pipeline). Do not run either twice in parallel.
3. **Check each against GitHub**: every verified thread carries exactly one SOVA reply naming the head and is resolved; a declined thread with a reason carries one `Declined at <head>:` reply with that reason and is resolved; needs-input and unprocessed threads are still open; the `sova-addressed` summary has one row per finding with its action or pending reason; a bot review was dismissed only on passing CI with every finding verified, and no human review was touched. Repeat the same call on the same head and confirm no new reply and no second summary.
4. **Rollback**: `sova config set agent.runtime claude-code` returns the dashboard Address PR action to the command route (the CLI already uses it, and an autonomous run uses the native pipeline under either runtime); delete a wrong reply by hand and unresolve its thread.

## LLM Providers

### Provider ABC (`sova/llm/provider.py`)

`LLMProvider` ABC with factory `create_provider(cfg: LLMConfig)`. It takes the whole `llm` config section, not individual kwargs, so a newly added field cannot silently no-op at a call site that was never updated to forward it. Four backends: `claude-code` (default), `litellm`, `hybrid`, `anthropic`. Module-level singleton via `get_provider()`/`set_provider()`.

### Claude Code CLI (`sova/llm/providers/claude_code.py`)

Shells out to `claude -p <prompt> --output-format json|stream-json`. Model aliases: `fast`->sonnet, `smart`->opus, `cheap`->haiku.

### LiteLLM (`sova/llm/litellm_provider.py`)

Automatic fallback: primary model fails, `fallback_model` is tried. Optional dependency guarded by `_HAS_LITELLM` flag.

### Wiring Requirement

Adding a provider config field without calling `set_provider(create_provider(cfg.llm))` at startup means the config has no effect. Wire in CLI (`sova/cli/app.py`) and dashboard (`sova/dashboard/app.py`); both delegate to `reload_provider(cfg)`, which is also the settings hot-reload path.

## Desktop Notifications (`sova/ipc/notifications.py`)

Fire-and-forget via `asyncio.create_task()`. Three backends by platform:

| Backend | Platform | Mechanism |
|---------|----------|-----------|
| `terminal-notifier` | macOS (preferred) | `run()` with `-appIcon`, `-group`, `-sound` |
| JXA | macOS (fallback) | `osascript -l JavaScript`, `json.dumps()` for escaping |
| `notify-send` | Linux | Standard `run()` call |

All paths wrapped in `try/except`: notifications never crash the pipeline.

## Agent Process Control (`sova/ipc/control.py`, `sova/ipc/runtime.py`)

`ClaudeCodeRuntime.spawn()` runs `claude -p` with `--permission-mode bypassPermissions`. A headless preamble instructs the model to act without confirmation. CLI commands must be framed as bash code blocks to prevent natural language interpretation. `AgentProcess` is a generic async subprocess handle; runtime-specific spawning logic lives in the corresponding `AgentRuntime` implementation.

`CodexRuntime.spawn()` runs `codex exec --json --sandbox {read-only|workspace-write}` instead, selected via `agent.runtime = "codex"`. Setup (browser login with keyring storage, the device-auth and stdin API-key fallbacks for browser-less environments, and the trusted-automation-only `CODEX_API_KEY` pattern) is covered end to end in [Codex Runtime Setup Guide](codex-runtime-setup.md); credential scrub/re-injection mechanics are in [security-guidelines.md](security-guidelines.md).

Lifecycle: SIGTERM with configurable wait, then SIGKILL. `ProcessTracker` maps `task_run_id -> AgentProcess` for crash detection.

## Handoff File I/O (`sova/ipc/handoff.py`)

Per-issue files at `.claude/agent-control/handoff-{issue}.json` with legacy `handoff.json` fallback; the closing summary of a PR with no issue goes to `handoff-pr-{n}.json`. Issue identifiers sanitized via regex (`^[A-Za-z0-9_-]+$`).

- `write_handoff_file()` / `read_handoff_file(issue=N)` for dashboard polling
- `write_handoff()` / `read_handoff()` for DB persistence (`TaskRun.handoff_json`)
- `read_all_handoff_files()` globs all per-issue files, sorted by `created_at` desc
- Pydantic `model_validate()` enforces schema. Parse errors return `None`, never raise

## Error Handling Tiers

| Tier | Behavior | Used for |
|------|----------|----------|
| Hard (raise `RuntimeError`) | Caller must handle | Primary operations: task fetch, PR create, state transition |
| Soft (log warning, return default) | Pipeline continues | Side effects: board moves, label changes, notifications |
