# Jira Cloud Configuration Guide

Step-by-step guide for configuring SOVA to work with Jira Cloud as a task source. Covers status discovery, JQL filter construction, status mapping, and a complete reference configuration.

## Prerequisites

Before starting:

1. A Jira Cloud instance with API access
2. A Jira API token (create at https://id.atlassian.com/manage-profile/security/api-tokens)
3. SOVA installed in your project (`sova install /path/to/project`)

## Step 1: Discover Your Jira Statuses

Every Jira project has a unique workflow with custom statuses. Before configuring SOVA, you need to discover and classify them.

### List all statuses in your project

```bash
# Replace YOUR_DOMAIN and PROJECT_KEY with your values
# Set credentials as environment variables first:
#   export JIRA_EMAIL="your-email@example.com"
#   export SOVA_TASK_JIRA_API_TOKEN="your-api-token"
curl -s -u "$JIRA_EMAIL:$SOVA_TASK_JIRA_API_TOKEN" \
  "https://YOUR_DOMAIN.atlassian.net/rest/api/3/project/PROJECT_KEY/statuses" \
  | python3 -m json.tool
```

This returns a JSON array of issue types, each containing a `statuses` array. Extract the unique status names:

```bash
curl -s -u "$JIRA_EMAIL:$SOVA_TASK_JIRA_API_TOKEN" \
  "https://YOUR_DOMAIN.atlassian.net/rest/api/3/project/PROJECT_KEY/statuses" \
  | python3 -c "
import json, sys
data = json.load(sys.stdin)
statuses = set()
for issue_type in data:
    for s in issue_type.get('statuses', []):
        cat = s.get('statusCategory', {}).get('name', '?')
        statuses.add((s['name'], cat))
for name, cat in sorted(statuses):
    print(f'  {name:30s} (category: {cat})')
"
```

### Classify statuses

Jira groups every status into one of three **status categories**: `To Do`, `In Progress`, and `Done`. SOVA uses these categories as a coarse signal, then refines with custom status mapping.

The category matters because **`statusCategory = "Done"` always maps to `done`**, regardless of any custom `jira_status_mapping` entry. The adapter checks the category before consulting the custom mapping.

Organize your statuses into a table like this:

| Jira Status | Category | SOVA State |
|-------------|----------|------------|
| To Do | To Do | `backlog` |
| Refinement | To Do | `needs_spec` |
| In Progress | In Progress | `in_progress` |
| Code Review | In Progress | `in_review` |
| Done | Done | `done` (automatic) |

## Step 2: Configure the Task Source

### Minimal configuration

Set the `[task_source]` keys via `sova config set` or the dashboard settings page (shown here in TOML form). Read any one of them back with `sova config get <key>`, e.g. `sova config get task_source.jira_jql_filter`:

```toml
[task_source]
type = "jira"
jira_base_url = "https://your-domain.atlassian.net"
jira_email = "your-email@example.com"
jira_project_key = "MYPROJ"
```

### API token

Enter the token in the project's dashboard settings page. SOVA stores it in the
OS Keychain when available and keeps only a marker in the project settings
database. `load_config()` resolves the marker, so every Jira consumer gets the
token. In a linked worktree with neither a `sova.toml` nor a settings database of its
own, `load_config()` reads the primary checkout's settings and looks the Keychain
entry up under that checkout's path (`sova/config/root.py`). A worktree that
carries its own `sova.toml` is a config source in its own right and keeps
resolving to itself, so it reads its own settings and Keychain entry. The lookup happens only when the config
is (re)loaded, since `load_config()` is cached, so a token added to the Keychain
after a process started is picked up on the next settings change or restart.

An environment variable also works for a CLI run started from that shell:

```bash
export SOVA_TASK_JIRA_API_TOKEN="your-api-token-here"
```

Verify that it is present without printing it:

```bash
test -n "$SOVA_TASK_JIRA_API_TOKEN" && echo "Jira token set"
```

The `jira_api_token` field uses `repr=False` to prevent accidental logging.

### Required fields

| Field | Description | Example |
|-------|-------------|---------|
| `type` | Must be `"jira"` | `"jira"` |
| `jira_base_url` | Your Jira Cloud instance URL | `"https://acme.atlassian.net"` |
| `jira_email` | Email for API authentication | `"dev@acme.com"` |
| `jira_api_token` | API token (dashboard Keychain storage or `SOVA_TASK_JIRA_API_TOKEN`) | |
| `jira_project_key` | Jira project key | `"MYPROJ"` |

### Optional fields

| Field | Description | Default |
|-------|-------------|---------|
| `jira_component` | Filter issues by component | `""` (all) |
| `jira_jql_filter` | Additional JQL clause appended to queries | `""` |
| `jira_status_mapping` | Map Jira status names to SOVA states | `{}` |
| `jira_priority_mapping` | Map Jira priority names to SOVA priorities (see "Priority Mapping" below) | `{}` |
| `jira_state_transitions` | Override transition names for state changes | `{}` |
| `jira_track_agent_work` | Track agent work on issues | `false` |

### Quick connection test

After configuring the task source, verify SOVA can connect before proceeding:

```bash
sova triage --dry-run 1   # Replace 1 with a real issue number
```

If the connection fails, check:

- API token is set in the environment (`echo $SOVA_TASK_JIRA_API_TOKEN`)
- Email matches the account that owns the API token
- `jira_base_url` does not have a trailing slash
- `jira_project_key` is the short key (e.g., `PROJ`), not the project name

## Step 3: Configure JQL Filters

### How JQL is constructed

SOVA builds JQL queries by combining multiple clauses with `AND`. The query is assembled in this order:

1. `project = PROJECT_KEY` (always present)
2. `statusCategory != Done` or `statusCategory = Done` (based on open/closed filter)
3. `component = "COMPONENT"` (if `jira_component` is set)
4. `(your_jql_filter)` (if `jira_jql_filter` is set, wrapped in parentheses)
5. `labels = "label"` (for each label filter)

The parentheses around `jira_jql_filter` matter for operator precedence. Without them, an `OR` in your filter would break the scoping:

```
# Without parentheses (hypothetical):
project = MYPROJ AND status != Done AND type = Bug OR type = Story
# Would match ALL Stories in ANY project due to OR precedence

# With parentheses (actual SOVA behavior):
project = MYPROJ AND status != Done AND (type = Bug OR type = Story)
# Correctly scopes to MYPROJ only
```

For example, with this config:

```toml
[task_source]
type = "jira"
jira_project_key = "PROJ"
jira_component = "Backend"
jira_jql_filter = 'issuetype in (Bug, Story, Task)'
```

SOVA generates:

```
project = PROJ AND statusCategory != Done AND component = "Backend" AND (issuetype in (Bug, Story, Task))
```

### Common JQL filter recipes

**Filter by issue type**:
```toml
jira_jql_filter = 'issuetype in (Bug, Story, Task)'
```

**Exclude sub-tasks**:
```toml
jira_jql_filter = 'issuetype != Sub-task'
```

**Filter by sprint**:
```toml
jira_jql_filter = 'sprint in openSprints()'
```

**Filter by priority**:
```toml
jira_jql_filter = 'priority in (High, Highest, Critical)'
```

**Filter by fix version (milestone)**:
```toml
jira_jql_filter = 'fixVersion = "v2.0"'
```

**Combine multiple conditions**:
```toml
jira_jql_filter = 'issuetype in (Bug, Story) AND sprint in openSprints() AND priority != Lowest'
```

### Quoting rules

JQL values containing spaces or special characters must be double-quoted. In TOML, use single-quoted strings to avoid escaping:

```toml
# Single quotes in TOML avoid needing to escape the double quotes in JQL
jira_jql_filter = 'status = "In Progress"'
```

If you must use double-quoted TOML strings, escape the inner quotes:

```toml
jira_jql_filter = "status = \"In Progress\""
```

### Gotcha: do not duplicate the component clause

When `jira_component` is set, SOVA automatically appends `component = "COMPONENT"` to every query. Do not also include a component clause in `jira_jql_filter`, or the query will have a redundant (or conflicting) condition:

```toml
# WRONG: component appears twice in the generated JQL
jira_component = "Backend"
jira_jql_filter = 'component = "Backend" AND issuetype = Bug'

# CORRECT: let jira_component handle component filtering
jira_component = "Backend"
jira_jql_filter = 'issuetype = Bug'
```

## Step 4: Configure Status Mapping

### Default mapping

SOVA ships with these built-in Jira-to-SOVA status mappings:

| Jira Status | SOVA State |
|-------------|------------|
| `To Do` | `backlog` |
| `Backlog` | `backlog` |
| `Open` | `backlog` |
| `Refinement` | `needs_spec` |
| `New` | `needs_spec` |
| `In Progress` | `in_progress` |
| `Code Review` | `in_review` |
| `Review` | `in_review` |

Any Jira status in the `Done` category (regardless of its name) is always mapped to `done`. This is checked before the custom mapping and cannot be overridden.

### Valid SOVA states

These are the valid SOVA task states you can use as mapping targets:

| State | Description |
|-------|-------------|
| `backlog` | Not yet triaged or ready for work |
| `triaged` | Triaged by SOVA, awaiting research |
| `researched` | Researched, ready for development |
| `in_progress` | Currently being developed |
| `in_review` | PR created, under review |
| `done` | Completed and merged |
| `needs_spec` | Requires specification before development |
| `human_only` | Flagged for human-only work, SOVA will skip |

### Custom status mapping

If your Jira project uses custom status names, add them to `jira_status_mapping`. The keys are exact Jira status names (case-sensitive), and the values are SOVA state strings:

```toml
[task_source.jira_status_mapping]
"Selected for Development" = "backlog"
"Dev In Progress" = "in_progress"
"QA Review" = "in_review"
"Waiting for Deployment" = "in_review"
```

Custom mappings are merged on top of the defaults. To override a default, specify the same Jira status name with a different SOVA state:

```toml
[task_source.jira_status_mapping]
# Override the default "New" -> "needs_spec" to treat it as backlog instead
"New" = "backlog"
```

### TOML syntax for status names with spaces

TOML inline tables and dotted keys handle quoted keys differently. For `jira_status_mapping`, use the subsection syntax shown above. The key must be quoted when it contains spaces:

```toml
# Correct: subsection syntax with quoted keys
[task_source.jira_status_mapping]
"Ready for Dev" = "backlog"
"In Code Review" = "in_review"
```

Inline table syntax also works but is harder to read:

```toml
[task_source]
jira_status_mapping = {"Ready for Dev" = "backlog", "In Code Review" = "in_review"}
```

### Unmapped status warning

When SOVA encounters a Jira status that is not in the default or custom mapping (and is not in the `Done` category), it logs a warning:

```
status.unmapped  status="Awaiting QA"  issue=PROJ-42  hint="Add task_source.jira_status_mapping via `sova config set` or the dashboard settings page"
```

This warning helps you discover statuses you need to map. The issue defaults to `backlog` when unmapped.

### Resolution precedence

The adapter resolves SOVA state in this order:

1. **`statusCategory = "Done"`**: always maps to `done`, overriding everything below (consistent with GitHub adapter where CLOSED always wins)
2. **`agent:` labels**: if the issue has an `agent:triaged`, `agent:in-progress`, etc. label, that takes priority over status mapping
3. **Custom `jira_status_mapping`**: checked against the Jira status name
4. **Default mapping**: the built-in status mapping table
5. **Fallback**: `backlog` (with an unmapped warning)

## Priority Mapping

SOVA reads an issue's priority from Jira's native `priority` field, never from `priority:` labels. The built-in table maps the common names (Blocker, Highest/Critical, Major/High, Normal/Medium, Minor/Low/Trivial/Lowest), `Urgent` (critical) and the MoSCoW names (Must Have high, Should Have medium, Could Have, Won't Have and Optional low). Matching ignores case and surrounding whitespace, and strips a `P<n> - ` prefix and a ` (migrated)` suffix, so `P1 - Critical`, `Critical (migrated)` and `P2 - High (migrated)` resolve too. `Unprioritized`, or no priority at all, is `undefined`.

Any other name resolves to `undefined` and logs `priority.unmapped` once per name. Map it with `jira_priority_mapping` (Jira priority name to one of `blocker`, `critical`, `high`, `medium`, `low`, `undefined`), which is checked before the built-in table and wins over it:

```bash
sova config set task_source.jira_priority_mapping '{"P1 - Urgent": "critical", "Nice to have": "low"}'
```

The settings page edits the same value as JSON text. Saving replaces the whole mapping, and an unknown level is rejected. If `sova.toml` also sets the mapping and cannot be updated, the save warns that entries removed here stay in effect until the file is edited.

A planner-created ticket gets the planner's priority in the native field, using a name the project's create screen allows for that issue type. When the screen has no priority field, or its scheme has no name for the level, the field is left out (logged as `create_issue.priority_omitted`) and Jira applies its default. SOVA reads every page of the create metadata (going by Jira's `isLast` or `total`, since Jira may return fewer entries per page than asked for), and a lookup that fails (Jira unreachable or erroring) is not remembered, so the next ticket retries it.

A PR row on the Work page whose ticket is outside the queue (excluded by `jira_jql_filter`) gets the ticket's priority, key and status from one bulk fetch per refresh (at most 100 tickets, cached for two minutes per Jira project, account, token and mapping, so a credential or mapping change is not answered from the old entry). This fetch is for display and ranking only: it never adds work to the queue. If Jira cannot be reached, the lookup fails in any other way, or the ticket is not found, the row falls back to its PR's `priority:` label; a ticket Jira returns in an unexpected shape is skipped (logged as `bulk_fetch.unparseable_issue`) without dropping the others.

## Step 5: Configure State Transitions (Optional)

When SOVA changes an issue's state (e.g., moving it to "In Progress" when starting development), it triggers Jira workflow transitions. SOVA tries a list of common transition names by default:

| Target State | Default Transition Names Tried |
|--------------|-------------------------------|
| `backlog` | `To Do`, `Backlog`, `Open` |
| `in_progress` | `In Progress`, `Start Progress` |
| `in_review` | `In Review`, `Review` |
| `done` | `Done`, `Closed`, `Resolved`, `Close` |

If your workflow uses different transition names, override them with `jira_state_transitions`:

```toml
[task_source.jira_state_transitions]
in_progress = "Start Work"
in_review = "Move to Review"
done = "Resolve Issue"
```

The keys are SOVA state strings (the target state), and the values are the Jira transition name to trigger. The custom transition name is tried first; if it does not match any available transition, the defaults are tried as a fallback.

### Discovering available transitions

To see what transitions are available for a specific issue:

```bash
curl -s -u "$JIRA_EMAIL:$SOVA_TASK_JIRA_API_TOKEN" \
  "https://YOUR_DOMAIN.atlassian.net/rest/api/3/issue/PROJ-42/transitions" \
  | python3 -c "
import json, sys
data = json.load(sys.stdin)
for t in data.get('transitions', []):
    to_status = t.get('to', {}).get('name', '?')
    print(f'  id={t[\"id\"]:4s}  name=\"{t[\"name\"]}\"  -> {to_status}')
"
```

Note: available transitions depend on the issue's current status. Run this for issues in each status to build a complete picture.

### State labels are authoritative; workflow transitions are best-effort

`triaged`, `researched`, `needs_spec`, and `human_only` have no entry in the
default transition table above and are not meant to gain one: they are SOVA's
own lifecycle labels, with no corresponding Jira workflow status on most
boards. A typical team board, for example, has no "Researched" status between
"Backlog" and "In Progress", and should not be forced to invent one just to
satisfy SOVA.

SOVA always writes the `agent:*` label for the target state, whether or not a
matching Jira transition exists. The label is what `get_state()` reads back
(see Resolution precedence above: a matched `agent:` label wins outright over
status mapping), so it is the authoritative record of agent lifecycle state.
The workflow transition, when a matching one exists for the target state
(`in_progress`, `in_review`, `done`, or a status you've mapped via
`jira_state_transitions`), is a secondary, best-effort mirror for human
visibility on the Jira board: moving the ticket to "In Progress" is a nice
signal for a teammate glancing at the board, but SOVA's own gates never depend
on it. This also means SOVA never needs Jira workflow-administration
permission to track its own state correctly.

## Reference Configuration

Complete working example based on a real Jira Cloud project:

```toml
# Settings shown in TOML form; they live in the project database.
# Apply each with `sova config set <key> <value>`.

github_repo = "org/my-project"
github_user = "my-github-user"

[task_source]
type = "jira"
jira_base_url = "https://acme.atlassian.net"
jira_email = "developer@example.com"
jira_project_key = "PROJ"
jira_component = "Backend"
jira_jql_filter = 'issuetype in (Bug, Story, Task) AND sprint in openSprints()'

[task_source.jira_status_mapping]
"To Do" = "backlog"
"Refinement" = "needs_spec"
"In Progress" = "in_progress"
"Code Review" = "in_review"
"Release Pending" = "in_review"

[task_source.jira_state_transitions]
in_progress = "In Progress"
in_review = "Code Review"
done = "Done"
```

With corresponding environment variable:

```bash
export SOVA_TASK_JIRA_API_TOKEN="your-jira-api-token"
```

### What this configuration does

1. Connects to Jira Cloud at `acme.atlassian.net`
2. Scopes issues to the `PROJ` project, `Backend` component
3. Filters to bugs, stories, and tasks in open sprints only
4. Maps five Jira statuses to SOVA states (anything in the `Done` category is automatically mapped to `done`)
5. Configures explicit transition names for moving issues between states
6. Uses GitHub for PRs and code hosting (Jira for issue tracking only)

### Verifying the complete setup

After configuring all sections, verify the full setup works end-to-end:

```bash
sova triage --dry-run 1   # Replace 1 with a real issue number
```

This tests connection, JQL filters, status mapping, and transitions together. If the basic connection test (Step 2) passed but this fails, the issue is likely in your JQL filter or status mapping configuration.

## Troubleshooting

### Authentication failures (401 Unauthorized)

If you see 401 Unauthorized errors, verify:

1. API token is valid and not expired (regenerate at https://id.atlassian.com/manage-profile/security/api-tokens)
2. Email matches the account that owns the token
3. Environment variable is set: `echo $SOVA_TASK_JIRA_API_TOKEN`
4. Token has access to the target project (some Jira instances restrict API access per project)

### Dashboard triage reports an unreadable token

Save the Jira token in Settings or unlock the Keychain for the account running
the SOVA server. For a server that cannot access a login Keychain, set
`SOVA_TASK_JIRA_API_TOKEN` in the server environment and restart the server.
After restoring access, start triage again from Work. The failed launch's
details are available in Work history.

### "status.unmapped" warnings

Add the reported status name to `jira_status_mapping` via `sova config set` or the dashboard settings page. See the warning log for the exact status name and issue key.

### Issues stuck in backlog despite being "In Progress" in Jira

The most common cause is a missing status mapping. If your Jira uses a custom status name like "Dev In Progress" instead of the default "In Progress", SOVA falls back to `backlog`. Add the mapping:

```toml
[task_source.jira_status_mapping]
"Dev In Progress" = "in_progress"
```

### Transitions not triggering

Run the transition discovery command (above) for the issue in question. The transition name in `jira_state_transitions` must exactly match one of the available transition names (not the target status name, which may be different).

### "Done" status overrides custom mapping

This is by design. Any Jira status in the `Done` category is always treated as `done` by SOVA. If you have a status like "Awaiting Deploy" that is in the `Done` category but should not be `done` in SOVA, you need to change its category in your Jira workflow settings.

### Duplicate component in JQL

If you see unexpected query results, check that you are not specifying `component` in both `jira_component` and `jira_jql_filter`. SOVA auto-appends the component clause when `jira_component` is set.

## Related Documentation

- [Integration Guidelines](integration-guidelines.md): high-level integration patterns for all adapters
- [Security Guidelines](security-guidelines.md): credential handling for Jira API tokens
- [AGENTS.md](../AGENTS.md): adapter ABC contract and Jira-aware pipeline outputs
