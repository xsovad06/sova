---
name: verify-local
description: Run a full smoke test of SOVA CLI, install, sync, adapters, and dashboard on the local machine.
user-invocable: true
---

# Verify Local

Run a 6-phase smoke test to verify SOVA works end-to-end on this machine. Exercises real CLI commands, creates a temp project, checks adapter creation, and briefly starts the dashboard.

Context: $ARGUMENTS

## Instructions

### Phase 1: CLI Entrypoints

Verify the CLI loads and new subcommands are registered:

```bash
sova --help
sova --version
sova doctor --help
sova commands sync --help
```

All four must exit 0. If any fails, report which one and stop.

### Phase 2: sova doctor

Run the doctor on the SOVA project itself:

```bash
sova doctor --project .
```

Expected: exit 0, all required checks pass (Python, git, gh, claude). Report the output table.

### Phase 3: Fresh Project Install

Test the full install pipeline on a disposable temp project:

```bash
tmp=$(mktemp -d)
git init "$tmp/smoke-test"
```

Then run:
```bash
sova install "$tmp/smoke-test"
```

Verify these artifacts exist:
- `$tmp/smoke-test/.claude/sova.db` (config is database-backed; `sova install` writes no TOML)
- `$tmp/smoke-test/.claude/commands/` (non-empty)
- `$tmp/smoke-test/.claude/agent-memory/MEMORY.md`

Run doctor on the new project:
```bash
sova doctor --project "$tmp/smoke-test"
```

Clean up:
```bash
rm -rf "$tmp/smoke-test"
```

Report PASS if all artifacts exist and install exits 0.

### Phase 4: Command Sync

Check the installed commands without writing anything (`sova commands sync` would rewrite every registered project):

```bash
sova commands diff
```

PASS when it exits 0 and prints a result. Drift it reports is information for the summary, not a failure.

### Phase 5: Adapter Factory

Verify the adapter factory creates both adapter types correctly:

```bash
python3 -c "
from sova.config.models import ProjectConfig, TaskSourceConfig
from sova.adapters import create_adapter

# GitHub adapter
cfg = ProjectConfig(github_repo='test/repo', github_user='testuser')
a = create_adapter(cfg)
assert a.__class__.__name__ == 'GitHubAdapter', f'Expected GitHubAdapter, got {a.__class__.__name__}'
assert a.github_user == 'testuser'
print('  GitHub adapter: OK')

# Jira adapter
cfg = ProjectConfig(task_source=TaskSourceConfig(
    type='jira',
    jira_base_url='https://test.atlassian.net',
    jira_email='test@example.com',
    jira_api_token='test-token',
    jira_project_key='TEST',
))
a = create_adapter(cfg)
assert a.__class__.__name__ == 'JiraAdapter', f'Expected JiraAdapter, got {a.__class__.__name__}'
assert a.project_key == 'TEST'
print('  Jira adapter: OK')

# Unknown type raises ValueError
try:
    ts = TaskSourceConfig()
    ts.type = 'unknown'
    create_adapter(ProjectConfig(task_source=ts))
    assert False, 'Should have raised ValueError'
except ValueError as e:
    assert 'Unknown adapter type' in str(e)
    print('  Unknown type rejection: OK')

print('  All adapter checks passed')
"
```

Exit 0 = PASS.

### Phase 6: Dashboard Smoke Test

Start a dashboard for a throwaway project on a spare port, check that it answers, and stop it, in one block (each block is its own shell, so `$DASH_PID` would be gone in the next). Never use this project's own directory or port 8111: a second server on the same database can take over, and on exit stop, the agents of the running one.

```bash
PROJ=$(mktemp -d)
git -C "$PROJ" init -q
sova dashboard --project "$PROJ" --port 8119 > /dev/null 2>&1 &
DASH_PID=$!
RESULT=FAIL
for _ in 1 2 3 4 5 6 7 8 9 10; do
  sleep 1
  if curl -sfL -o /dev/null http://localhost:8119/; then RESULT=PASS; break; fi
done
kill "$DASH_PID" 2>/dev/null
wait "$DASH_PID" 2>/dev/null
rm -rf "$PROJ"
echo "$RESULT"
```

This proves only that the server starts. For a change to templates, CSS or JavaScript, also open the changed pages as the `visual-audit` skill's Step 3.5 describes.

### Report

Print a summary table:

```
## Verify Local -- Results

Phase 1: CLI entrypoints ............ PASS/FAIL
Phase 2: sova doctor ................ PASS/FAIL
Phase 3: Fresh project install ...... PASS/FAIL
Phase 4: Command drift .............. PASS/FAIL
Phase 5: Adapter factory ............ PASS/FAIL
Phase 6: Dashboard smoke test ....... PASS/FAIL

N/6 phases passed.
```

If any phase fails, list the failure details below the table.

## Rules

- NEVER use emojis in any output
- Clean up all temp files and background processes, even on failure
- Do NOT modify the SOVA project or its config. This is read-only verification
- If a phase fails, continue to the next phase (report all results, not just first failure)
