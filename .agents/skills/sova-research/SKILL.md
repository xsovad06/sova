---
name: sova-research
description: "Investigate a task and produce a structured research assessment for autonomous development."
---

# Research

Investigate a task's codebase impact and produce a structured research assessment. Designed for autonomous execution: always writes findings back to the tracker. For interactive pre-development planning, use the `sova-spec` skill instead.

**Task**: the arguments provided when this skill is invoked

## Instructions

### Step 1: Fetch the Task

Get the issue number or ticket key from `the arguments provided when this skill is invoked`. If empty, stop with an error.

Determine the task source by running `sova config` and reading the `task_source` row (configuration lives in `.claude/sova.db`, not in a file).

**GitHub** (the default):
```bash
gh issue view <arguments> --json number,title,body,labels,milestone
```

**JIRA** (`task_source.type = "jira"`):
```bash
jira issue view <arguments> --plain
```

Save the original description verbatim.

If the issue has no description or body, report "Issue has no description; needs specification before research" and stop.

If the issue body already contains a `## Research` section, report "Issue already has a research section; ready for development" and stop.

### Step 2: Read Project Context

Read whatever exists; skip files that are missing:
- `CLAUDE.md` and `AGENTS.md` for project conventions
- `.claude/rules/architecture.md` for component overview and design decisions
- The cookbook for known patterns and past mistakes: the `README.md` index of `.claude/agent-memory/cookbook/` plus the domain files relevant to this task when that directory exists, otherwise `.claude/agent-memory/cookbook.md`; also `.claude/agent-memory/common-mistakes.md` if present

### Step 3: Explore the Codebase

Based on the issue, investigate the affected areas. Use file reads, grep, and search; do not guess from file names alone.

1. **Identify affected files**: find every file that needs to be modified, created, or deleted. Read the actual source to confirm.
2. **Find the pattern**: locate the closest existing implementation to follow. Note specific file paths, class names, and method signatures.
3. **Check for data model changes**: determine if DB models, schemas, or migrations are needed.
4. **Check for API changes**: identify new or modified endpoints with request/response shapes.
5. **Find reusable code**: identify utilities, base classes, test fixtures, and patterns that the implementation should use. Reference specific functions and classes.
6. **Anticipate edge cases**: based on reading the actual code, identify failure modes and edge cases not obvious from the issue description.
7. **Check for UI implications**: templates, components, user-facing behavior changes.
8. **Design implementation approach**: produce a concrete 3-6 step plan referencing specific files.

Be thorough and concrete. Reference actual file paths, function names, and line numbers from your exploration.

### Step 4: Estimate Complexity

Rate complexity by how hard the change is to get right, not by its size. The rating picks the model that develops the issue, so a large mechanical change can be simple and a small change to signal handling can be complex:
- **trivial**: a mechanical edit in one place (a typo, a constant, a docs line)
- **simple**: one area, closely following an existing pattern
- **moderate**: a few modules or a new behavior, with a pattern to follow and effects that stay local
- **complex**: changes a contract other code relies on (an ABC, API, schema or state machine), process lifecycle, signals, concurrency, persistence or security; or several parts must change together; or no existing pattern fits
- **epic**: spans several subsystems and should be split

Size only breaks a tie between two neighbouring ratings.

### Step 5: Write Research Back to Tracker

Append the research assessment to the issue/ticket body. Format:

```markdown
## Research

**Issue**: {title}
**Complexity**: {complexity rating}

{One paragraph summary of findings and recommended approach}

### Affected Files

- `path/to/file.py` (modify): What needs to change and why
- `path/to/new_file.py` (create): Purpose of the new file

### Pattern Reference

Follow the implementation in `path/to/reference.py` (class/method name).
Similar work was done in {ticket/PR reference if found}.

### Data Model Changes

{Description of schema/model changes, or "None required."}

### API Changes

{Description of endpoint changes, or "None required."}

### Dependencies

- `path/to/utility.py`: FunctionName, how to reuse it
- `path/to/base_class.py`: ClassName, extend for this implementation

### Edge Cases

- Edge case 1
- Edge case 2

### Suggested Approach

1. Step one: what and where
2. Step two: what and where
3. Step three: what and where

### UI Notes

{UI implications, or omit this section if none.}

### Unresolved Questions

Items that genuinely require human judgment: business rules, scope boundaries, UX \
preferences, or external system behavior that cannot be determined from the codebase. \
Do NOT include questions answerable by reading existing code, conventions, or patterns. \
If no such questions exist, omit this section.

- Question 1: context for why this cannot be determined from code
```

Write the updated body back to the tracker. You MUST append the research to the issue description/body, NOT as a comment. The body you write replaces the whole description, so it must be the live original followed by your section, and nothing else:

- Use a temp file that you create in this step, named for this issue (`mktemp` with the issue number in the template, so a concurrent run never shares a path), and remove it with a `trap` on EXIT. Never reuse, read or edit a temp file this run did not create: a leftover file may hold another issue's body.
- Run the tracker CLI from the project root (`cd "$(git rev-parse --show-toplevel)"`), so it resolves the right repository.
- GitHub: build the file from a fresh read of the issue body (not from memory or an earlier file), then append your section.
- JIRA is the exception, because jira-cli has no raw description output to redirect: run `jira issue view the arguments provided when this skill is invoked` first, and only if it shows the description unchanged from Step 1, copy the Step 1 description verbatim into the file, then append your section. If it differs, stop without editing.
- If the fresh read fails or returns an empty or whitespace-only body, stop without editing: writing then would replace the description with your section alone.

**GitHub**:
```bash
cd "$(git rev-parse --show-toplevel)"
BODY=$(mktemp "${TMPDIR:-/tmp}/research-<arguments>.XXXXXX")
trap 'rm -f "$BODY"' EXIT
gh issue view <arguments> --json body --jq .body > "$BODY" || { echo "Could not re-read the issue body; stopping" >&2; exit 1; }
grep -q '[^[:space:]]' "$BODY" || { echo "Issue body is empty on re-read; stopping" >&2; exit 1; }
cat >> "$BODY" <<'ISSUE_BODY'

<research section>
ISSUE_BODY
gh issue edit <arguments> --body-file "$BODY"
```

**JIRA** (requires `jira-cli` by ankitpokhrel):
```bash
cd "$(git rev-parse --show-toplevel)"
BODY=$(mktemp "${TMPDIR:-/tmp}/research-<arguments>.XXXXXX")
trap 'rm -f "$BODY"' EXIT
cat > "$BODY" <<'ISSUE_BODY'
<original description, as saved in Step 1 and re-checked against a fresh `jira issue view`>

<research section>
ISSUE_BODY
jira issue edit <arguments> --no-input < "$BODY"
```

After writing, fetch the issue again and verify all of the following. If any check fails, do not edit the body again with guessed content: restore the original description you saved in Step 1 verbatim, report the failure, and stop.

- The research section is in the description (not a comment).
- The description still starts with the original text you saved in Step 1, unchanged.
- The `**Issue**:` line in the research section is this issue's title (from Step 1).

### Step 6: Report

Output a brief summary of what was found:
```text
Research completed for #{number}: {title}
Complexity: {rating}
Affected files: {count}
Ready for development.
```

## Cross-References

- **Before research**: Issue should be triaged (has labels, is in TRIAGED state)
- **After research**: Run the `sova-develop` skill or the `sova-develop-full` skill with the issue number to implement
- **Interactive alternative**: Use the `sova-spec` skill with the issue number for human-in-the-loop planning

## Rules

- This command investigates only. Do NOT write any implementation code
- Do NOT create branches or modify project files
- Always write research back to the tracker: this is autonomous, not interactive
- Ground every recommendation in actual code found during Step 3
- If the issue lacks enough detail, report "needs specification" and stop rather than guessing
- NEVER use emojis in any output
