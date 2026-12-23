# Codex Runtime Setup Guide

How to authenticate and configure OpenAI's Codex CLI as SOVA's agent runtime
(`agent.runtime = "codex"`). This is a separate concern from
[AI Provider Setup Guide](ai-provider-setup-guide.md), which configures the
LLM backend the step pipeline calls in-process (`llm.provider`): Codex is a
coding-agent *runtime* (`sova/ipc/codex_runtime.py:CodexRuntime`), the subprocess
SOVA spawns to execute a pipeline step's instructions with real tool use
(file edits, shell commands), the same role `"claude-code"`
(`ClaudeCodeRuntime`, the default) plays. `agent.runtime` and `[codex]` in
`sova.toml` determine whether a project's agent spawns go through it;
nothing here changes which LLM a non-tool-using step call uses. One other
setting reaches the Codex CLI independently of `agent.runtime`:
`review.repo_context_agent` (default off) makes the reviewer role run its
own read-only `codex exec` repo-context sub-call, which reads `codex.model`
even while `agent.runtime = "claude-code"` (see
`ReviewerRole._gather_repo_context()`).

Command surface verified against `@openai/codex` 0.166.0 (npm, checked
2026-11-04). Codex CLI releases are external to SOVA: if a command below no
longer matches `codex --help` / `codex login --help` on your installed
version, trust the installed CLI's own `--help` output over this document,
and see "CLI version drift" below.

## One Supported Setup Path

There is exactly one recommended path, with two documented fallbacks for
environments that cannot use it, and one separate, narrower pattern for
trusted automation. Do not mix them: pick the browser login unless its
prerequisite (an interactive terminal plus a reachable browser) is
unavailable.

### 1. Install the Codex CLI

```bash
npm install -g @openai/codex
codex --version
```

### 2. Recommended: browser login, stored in the OS keyring

Codex stores the credential wherever its own `cli_auth_credentials_store`
setting points, and that setting defaults to `"file"`: a plaintext
`$CODEX_HOME/auth.json` (`~/.codex/auth.json`), not the OS keyring. Opt into
keyring storage before logging in, in Codex's own `~/.codex/config.toml`:

```toml
# ~/.codex/config.toml (Codex's own config, not sova.toml)
cli_auth_credentials_store = "keyring"   # or "auto"
```

The four accepted values are `"file"` (plaintext `auth.json`, the default),
`"keyring"` (OS credential store, fails when no backend is available),
`"auto"` (keyring when available, `auth.json` otherwise), and `"ephemeral"`
(in memory, for the current process only). `"keyring"` or `"auto"` is the
right choice for a workstation or a long-running server; if you leave the
default `"file"`, treat `~/.codex/auth.json` like a password, because it
holds a live credential in plaintext.

Then log in:

```bash
codex login
```

This opens a browser-based ChatGPT sign-in flow and hands the resulting
credential to the store selected above. SOVA never reads, copies, or
persists it: it runs a read-only readiness probe, `codex login status`
(never a model request; see `CodexRuntime.check_available()` and
`_probe_codex_auth()` in `sova/ipc/codex_runtime.py`). The one time SOVA
replaces this login is when you save a shared OpenAI key: that save runs
`codex login --with-api-key` with the key on stdin, which also replaces a
ChatGPT login (see
[Shared OpenAI Key](ai-provider-setup-guide.md#shared-openai-key)).

Verify:

```bash
codex login status
```

### 3. Fallback: no browser for the sign-in flow

`codex login`'s browser flow needs an interactive terminal and a reachable
browser. A headless or remote box has neither, so use one of the two
documented alternatives instead.

Still a ChatGPT sign-in, completed on another device:

```bash
codex login --device-auth
```

Or, for a machine that should authenticate with an API key rather than a
ChatGPT account, pipe the key into Codex's own login command (it reads the
key from stdin, so the value never reaches argv):

```bash
printenv OPENAI_API_KEY | codex login --with-api-key
```

Both paths still go through Codex's own login and credential-storage layer,
not SOVA, and both honour the `cli_auth_credentials_store` setting above.
`"keyring"` fails outright where no keyring backend is available (no
`gnome-keyring`/`kwallet`/`libsecret`, no D-Bus session), so a box like that
needs `"auto"` or the default `"file"`; with `"file"`, the credential lands
in plaintext `~/.codex/auth.json`.

### Trusted automation only: `CODEX_API_KEY`

This is a distinct pattern from the setup paths above, not another
alternative for routine local setup. The Codex CLI reads `CODEX_API_KEY`
from its process environment and, when set, that value **takes precedence
over every other auth method, including a keyring login already in
place** (`read_codex_api_key_from_env()` in Codex's own
`codex-rs/login/src/auth/manager.rs`). Setting it anywhere ambient (a shell
profile, a system-wide `launchctl` environment, a CI runner's persistent
env) silently overrides every `codex` invocation on that machine, not just
SOVA's, for as long as it stays set.

Use it only for a trusted automation context that deliberately wants
environment-based auth scoped to one process, never as a substitute for
`codex login` on a workstation or long-running server. SOVA's own use of it
is itself this narrow: `CodexRuntime.spawn()` re-injects it only into the
immediate `codex exec` child, scrubbing it from every other spawned runtime
by default. See "Codex/OpenAI Authentication" in
[security-guidelines.md](security-guidelines.md) for the full scrub/re-inject
mechanics, and never set it in a shared or persistent environment.

### Remediation: an already-set `CODEX_API_KEY` or `OPENAI_API_KEY`

If you previously followed guidance (including an earlier draft of this
project's own docs) that set `CODEX_API_KEY` or `OPENAI_API_KEY` globally,
remove it from every place it could persist, not just the current shell:

```bash
# Shell startup files
grep -rn "CODEX_API_KEY\|OPENAI_API_KEY" ~/.zshrc ~/.zprofile ~/.bashrc ~/.bash_profile ~/.profile 2>/dev/null

# macOS: a per-user launchd environment (affects GUI apps and every new
# shell, not just interactive ones)
launchctl getenv CODEX_API_KEY
launchctl getenv OPENAI_API_KEY
launchctl unsetenv CODEX_API_KEY
launchctl unsetenv OPENAI_API_KEY
```

Delete any matching `export CODEX_API_KEY=...` / `export OPENAI_API_KEY=...`
line the `grep` finds, open a fresh shell, and re-run `codex login status`
to confirm the CLI falls through to your saved login credential again.
Because the env var wins over a saved login unconditionally, a stray global
value is invisible until something changes which credential it was shadowing (e.g. a
revoked API key), at which point every `codex` invocation on the machine
fails, not just SOVA's.

## Configure SOVA

Configuration is database-backed (`.claude/sova.db`), and `load_config()`
resolves a key as env > database > `sova.toml` > default, so write these
through `sova config set` (or the dashboard settings page) rather than
hand-editing `sova.toml`: on a project whose TOML was already auto-migrated
into the database, a later TOML edit is shadowed by the stored row and
silently has no effect.

```bash
sova config set agent.runtime codex          # default: claude-code
sova config set codex.sandbox workspace-write   # or: read-only
sova config set codex.model ""               # empty: Codex CLI's own configured default
sova config set codex.reader_drain_timeout 10.0
sova config set codex.allow_unenforced_budget true  # required: Codex CLI cannot enforce a dollar cap
sova config set codex.billing_mode subscription     # or: unknown (default)
```

Codex has no mechanism to pass a dollar budget cap to `codex exec`, unlike
Claude Code's `--max-budget-usd`. Because every pipeline step requests a
budget (`agent.max_budget - ctx.cost_usd`, always positive), `agent.runtime
= "codex"` fails at the earliest pipeline step (`AssessStep`, before any
worktree is created) unless `codex.allow_unenforced_budget = true` is set,
accepting that cost runs unbounded (logged at warning level on every
spawn). `codex.billing_mode` records whether an authenticated session is
billed against a flat-rate ChatGPT subscription (`"subscription"`, no
incremental per-call dollar cost) or metered per token; it defaults to
`"unknown"` because neither a set `CODEX_API_KEY` nor `codex login
status`'s logged-in signal is positive evidence either way, and only an
explicit operator declaration promotes the recorded `CostSource` to
`SUBSCRIPTION` (recorded at $0). A `CODEX_API_KEY` env var, when set, still
always wins as confirmed metered billing, overriding this setting. So does an
API-key login SOVA made while saving a
[shared OpenAI key](ai-provider-setup-guide.md#shared-openai-key): SOVA records
it for the machine (`~/.config/sova/codex-api-key-login-*`, one per
`CODEX_HOME`), and every project that still declares `"subscription"` is priced
as metered. Run `codex login` to return to ChatGPT; the next spawn sees that
login in `codex login status` and drops the record.

A metered spawn (a `CODEX_API_KEY`, or `billing_mode` left at `"unknown"`)
records an estimated cost per turn,
`(input - cached) * input_rate + cached * cached_rate + output * output_rate`,
with rates from LiteLLM's price table (`litellm.model_cost`, so the `litellm`
extra must be installed), and `cost_source = "estimated"`. The estimate
counts toward `agent.max_budget` and the per-issue limit, which are checked
between steps (Codex still cannot stop a single spawn at a cap). The opt-in
lets one spawn overrun what is left, never start once nothing is: a spawn
whose remaining budget (`agent.max_budget - ctx.cost_usd`) is zero or less
is refused with a billing error, even with `codex.allow_unenforced_budget`
set, so a retrying step cannot keep launching metered spawns past the
budget. The Costs page marks every figure that includes an estimate (Total,
Today, 7-Day, the daily chart and the breakdown tables) with `~$`, and the
Work page's spend tile marks today's and the 7-day figure with `~`. Set `codex.model` for
the estimate to work: with it unset and a stream that names no model, the
turn cannot be priced and records $0 `unknown` (the warning says so), and a
rollout recovery reads the model from the rollout instead. A model
with no price entry (or no `litellm` installed), or a `turn.completed` that
reported no usable usage (missing, not an object, or no valid token count),
records $0 with `cost_source = "unknown"`. That is a lower bound, not a
known zero, so the step's and the run's combined source becomes `unknown`
too. A `turn.failed` or `error` event usually carries no usage: on a priced
model it records a $0 estimate, and the session's real spend is read from
its rollout file afterwards. An unpriced model also logs `codex.cost_unpriced_model` once
per model, whatever its usage looked like. Spend recovered from a killed
spawn's rollout file (issue #1395) is priced the same way and counted once.

Upgrading from a release before issue #1394: a project that never set
`codex.billing_mode` used to record Codex spend as $0. It is now estimated,
so it counts toward `agent.max_budget` and the per-issue budget, and a run
that used to finish may now pause between steps, or have a spawn refused
with a billing error once its remaining budget is spent (the error names
`codex.billing_mode = "subscription"` as the fix). SOVA logs
`codex.billing_mode_undeclared` once per process when this applies. On a
ChatGPT subscription, run `sova config set codex.billing_mode subscription`.

`sova config`'s summary table does not list these keys; `sova doctor` (see
"Verify" below) reports the resolved runtime, and the dashboard settings page
shows every `codex.*` value.

A project with no database yet (pre-`sova install`) reads the same keys from
`sova.toml`:

```toml
# sova.toml
[agent]
runtime = "codex"   # default: "claude-code"

[codex]
# model = ""             # empty: use Codex CLI's own configured default
# sandbox = "workspace-write"   # "read-only" | "workspace-write" (never "danger-full-access")
# reader_drain_timeout = 10.0
# allow_unenforced_budget = true   # required: Codex CLI cannot enforce a dollar cap
# billing_mode = "subscription"    # or: "unknown" (default)
```

Either source is overridable per process by environment variable, which wins
over both: `SOVA_AGENT_RUNTIME=codex`, and `SOVA_CODEX_` for `[codex]` fields
(e.g. `SOVA_CODEX_SANDBOX`).

`sandbox` is deliberately restricted to `"read-only"` and `"workspace-write"`
(a Pydantic `Literal`, see `CodexConfig` in `sova/config/models.py`):
`"danger-full-access"` is not a valid value, so a SOVA-spawned Codex agent
can never be configured with unrestricted filesystem/network access.
`"workspace-write"` is the default pipeline sandbox (confined to the
worktree, network per Codex's own policy); `"read-only"` denies every write
and all network access for the whole process tree, reserved for a role that
needs nothing but reads.

## Verify

```bash
sova doctor
```

`sova doctor` runs the same `check_available()` SOVA's own dashboard
Connections page uses (it probes whichever runtime `agent.runtime` names, so
set that to `"codex"` first): CLI presence (`codex --version`), then
`codex login status` to distinguish "not installed" from "installed but
logged out" from "installed and authenticated". No model request is made by
either check. For an API-key login, codex-cli 0.166 prints `API key configured`
and adds that the key is only checked when a request is sent, so doctor
reports `(API key configured)`: a revoked key still surfaces on the first
real `codex exec`, not here.

## Dashboard triage and tracker credentials

The dashboard runs both explicit triage and triage selected from an issue's
backlog state as a trusted `sova run` subprocess. The SOVA server checks Jira
token availability for Jira-backed runs. For GitHub-backed work and roles
that operate on GitHub PRs, it resolves the token for the configured GitHub
account before spawning. A Jira-only triage launch can proceed without that
GitHub token.

When the dashboard cannot read an issue to choose a role, it asks you to restore
tracker access or select a role explicitly. When a resume needs the previous
run's role and the database read fails, the dashboard asks you to retry after
restoring database access. The dashboard passes its resolved role to the CLI
so both use the same role even if the tracker or nickname settings change.

If the server cannot read a required credential, Work and run detail show the
failed launch and how to restore access. On macOS, the account running the
SOVA server must be able to read its saved Jira token from Keychain. A
successful `sova doctor` in a terminal checks that terminal's access.

A writing triage run finishes after the CLI exits successfully and the tracker
shows its triage state label. The normal `agent:triaged` label makes the issue
available for research. If the tracker or its configured credential is
unavailable when SOVA checks the result, the run is recorded as interrupted.
Dry runs and configurations with the state transition disabled require a
successful CLI exit. Developer steps that use Codex tools continue to run in
the configured sandbox.

## Network Access for Dashboard Commands

Pipeline role agents keep network access disabled in both Codex sandboxes. SOVA performs
their tracker calls, pushes and PR creation from its own process. Dashboard command
agents, started through `POST /api/agents/command`, run workflows such as
`/integrate-pr` that call `gh` directly. For these runs SOVA passes
`--config sandbox_workspace_write.network_access=true` to `codex exec`, allowing
GitHub and the local MCP endpoint while retaining the `workspace-write` filesystem
sandbox. A dashboard command with `codex.sandbox = "read-only"` fails at spawn with a
configuration error because that sandbox cannot provide the required network access.
When the target project's configured runtime is Codex, including on a multi-project
dashboard, `/address-pr` launches the native address-review pipeline instead. Codex
edits files in its workspace sandbox. SOVA fetches, stages, amends, validates and
pushes from the host process. This keeps shared Git metadata and process-level
tests outside the coding agent's sandbox.
The reviewer's read-only repo-context sub-call stays offline. For a full OpenAI-only
run, see [openai-only-runbook.md](openai-only-runbook.md).

## Rollback to Claude Code

One setting change, no code change and no data migration:

```bash
sova config set agent.runtime claude-code
```

`SOVA_AGENT_RUNTIME=claude-code` does the same for a single process, and
`"claude-code"` is the implicit default if the setting is cleared entirely.
Restart a running `sova server` for the change to take effect in it.
Existing Codex credentials are untouched either way: SOVA never stored any in
the first place.

## Mid-Flight Rotation

Rotating or revoking a credential (keyring re-login, or changing
`CODEX_API_KEY`) does not affect a Codex agent process already spawned and
running: `CodexRuntime.spawn()` resolves the credential once, at spawn time,
and the already-running `codex exec` child keeps whatever environment and
cached login state it started with. An in-flight run is unaffected by a
rotation until it exits and a new one spawns; there is no live credential
refresh inside a single `codex exec` invocation triggered by SOVA.

## Edge Cases Summary

| Situation | What to do |
|---|---|
| No browser or interactive terminal (remote/headless) | `codex login --device-auth`, or `printenv OPENAI_API_KEY \| codex login --with-api-key` for API-key auth |
| No OS keyring backend on this machine | Leave `cli_auth_credentials_store` at `"auto"`/`"file"`; with `"file"` the credential is plaintext in `~/.codex/auth.json` |
| `codex` commands in this guide don't match the installed CLI | Trust `codex --help` / `codex login --help`; see "CLI version drift" |
| `CODEX_API_KEY`/`OPENAI_API_KEY` set globally from old guidance | See "Remediation" above; unset from shell profiles and `launchctl` |
| Credential rotated while an agent run is in progress | That run keeps its original credential/env until it exits; unaffected until the next spawn |
| Rolling back from Codex to Claude Code | `sova config set agent.runtime claude-code`; no other change needed |
| A run killed mid-spawn (restart, SIGTERM) | Its spawn's tokens are recovered from the rollout file under `CODEX_HOME` (default `~/.codex`) when the step attempt ends, or the run is recovered, resumed or unwinds; a symlinked `sessions` directory is followed; keep `CODEX_HOME` the same for the server and `sova run`, and keep `~/.codex/sessions` |

## CLI Version Drift

`codex exec`'s flag names (`--sandbox`, `--config`, `--model`, `--json`) are hardcoded
in `_codex_exec_args()` (`sova/ipc/codex_runtime.py`), so a CLI release that
renames or drops one of them surfaces as a failing `codex exec` invocation
at spawn time, with the CLI's own usage error in the agent's stderr; the fix
is a code change to that one argv builder, not a config toggle.

Only one part of the invocation is probed at runtime instead of assumed:
whether the installed CLI reads an omitted PROMPT positional from stdin.
`_probe_codex_stdin_prompt_support()` parses the installed `codex exec
--help` output itself rather than keying off a version cutoff, which would
silently become wrong on the next release. A future CLI release that
restructures that `--help` output in a way the probe can no longer recognize
raises `CodexStdinProbeAmbiguousError` at spawn time rather than silently
falling back to argv delivery, so that breaking change also surfaces as a
loud error instead of a silently wrong prompt-delivery path. The pytest consistency
test (`tests/test_codex_runtime_setup_docs.py`) guards the runtime name,
sandbox literal values, and install/check commands documented above against
the actual implementation; it cannot verify the *installed* CLI's own flag
set, only that this document's claims about SOVA's own code are current.
