# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.1.x   | Yes       |

## Reporting a Vulnerability

**Do not open a public issue for security vulnerabilities.**

Use GitHub's built-in [private vulnerability reporting](https://github.com/xsovad06/sova/security/advisories/new) to submit a report. Include:

- A description of the vulnerability
- Steps to reproduce
- Potential impact
- Suggested fix (if any)

### What to Expect

- **Acknowledgement** within 48 hours
- **Assessment** within 1 week
- **Fix or mitigation** timeline communicated after assessment

## Scope

### In Scope

- Authentication or authorization bypass in SOVA's adapter layer
- Secrets leaking through logs, error messages, or handoff files
- Command injection via task titles, issue bodies, or configuration values
- Unsafe file operations (path traversal, symlink attacks) in worktree or output handling

### Out of Scope

- Vulnerabilities in upstream dependencies (report to those projects directly)
- Issues requiring physical access to the host machine
- Social engineering attacks
- Denial of service against the local dashboard (single-user tool)

## Security Design

SOVA stores secrets in three places. The first is the operating system's credential store; the other two are files under `.claude/`, protected by file mode only.

### Where Secrets Live

- **OS keyring**: `llm.api_key`, `task_source.jira_api_token`, `notification.ntfy_token` and `notification.email_smtp_password` (`RESOLVED_SECRET_KEYS` in `sova/llm/keyring_store.py`). When a keyring backend is usable, saving one of them moves the value into the keyring and leaves a non-secret sentinel in the database. Without a usable backend (for example headless Linux with no Secret Service), or for a value saved earlier and never moved with the Settings page's "Move to keychain" action, the value stays a plaintext database row.
- **Plaintext rows in `.claude/sova.db`**: every other secret-typed setting is a plaintext JSON row in the `project_settings` table. These rows are not encrypted and not in the keyring: `notification.email_smtp_user`, `notification.slack_webhook_url`, `notification.webhook_headers`, `mcp.atlassian.token`, `mcp.token_secret`, `dashboard.csrf_secret` and `telemetry.hub_token`.
- **`.claude/mcp_secret`**: when `mcp.token_secret` is empty, SOVA generates the MCP token signing secret and writes it to this file, created at mode 0600.

GitHub credentials stay in the `gh` CLI's credential store or the environment (`GH_TOKEN`); SOVA does not store them.

### File Modes and Backups

SOVA creates `.claude/sova.db`, its `-wal` and `-shm` sidecars, and the backups it writes itself (`sova.db.bak` and `sova.db.bak.1`, from migrations and `sova db backup`; the server's daily `sova.db.daily*`; the `sova.db.pre-restore` copies `sova db restore` keeps, with their sidecars) at mode 0600, so only the owning user can read them. Anyone who can read those files as that user, or as root, can read the plaintext secrets in them.

A copy made by hand keeps whatever mode its creator gave it, so the 0600 policy does not cover it. `sova doctor` warns about every `.claude/sova.db*` file not at mode 0600, except the migration lock, pending-migration record and settings stamp beside the database, which hold no secrets. Fix one with `chmod 600 <file>`; doctor never changes a mode itself.

SOVA's own repository ignores these files in its `.gitignore`, but an installed project's `.gitignore` is the project's own and SOVA never edits it. `sova install` writes `/.claude/sova.db*`, `/.claude/mcp_secret` and its other runtime paths into the project's `.git/info/exclude` instead, so a project installed before that, or one whose exclude file was reset, can still commit a database copy. `sova doctor` checks this: it warns about each secret-bearing `.claude/` file (the database, its sidecars and backups, including a daily backup not written yet, every other `.claude/sova.db*` file, and `mcp_secret`) that git does not ignore (fix: `sova install --update`), and about each one git already tracks, read from the index so a copy deleted from disk without staging the removal still counts (fix: `git -C <checkout> --literal-pathspecs rm --cached <path>`, which always names the checked checkout, the owning one for a linked worktree). A path with both problems gets one row naming both fixes. `sova install --update` writes only the local exclude file, so a project ignore rule that re-includes the path outranks it (`git check-ignore -v` shows which). Doctor never edits ignore files or the index.

A setting moves into the keyring one key at a time, each together with the code that reads it, because moving the storage alone would hand that code the sentinel instead of the credential. A value already stored as plaintext moves only through the explicit "Move to keychain" action.

See the [README](README.md) for architecture details and `docs/security-guidelines.md` for the credential-handling rules in the code.
