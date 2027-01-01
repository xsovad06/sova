---
description: Review changed code as a senior engineer before pushing. Scores findings by priority and addresses all of them. Run before `/pr` to catch issues early.
argument-hint: "<scope>"
example: "/sova:review"
category: core
inputs:
  - scope
outputs:
  - review_score
  - findings
---

## Name
sova:review

## Synopsis
```
/sova:review <scope>
```

## Description

Review changed code as a senior engineer before pushing. Scores findings by priority and addresses all of them. Run before `/pr` to catch issues early.

## Implementation

# Code Review

Act as an independent senior engineer and a domain expert in the project's tech stack and patterns. Find real problems; do not nitpick style or add noise.

Scope: $ARGUMENTS

## 1. Gather the Diff

Resolve the base branch, then read the commit structure to understand intent. Later blocks may run in a separate shell, so they re-assign `BASE`:

```bash
BASE=$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#^origin/##')
BASE=${BASE:-main}
git fetch --quiet origin "$BASE"
git log --oneline "origin/$BASE..HEAD"
```

Determine the review scope:

- **No arguments**: review all commits on the current branch vs the base branch (`git diff "origin/$BASE"...HEAD`) plus tracked uncommitted changes, staged and unstaged (`git diff HEAD`); list and inspect untracked files separately with `git ls-files --others --exclude-standard`
- **PR number**: fetch its diff via `gh pr diff <number>`. Only on HTTP 406 `too_large`, read local git (no checkout or `FETCH_HEAD`): with `<base>` and `<sha>` from `gh pr view <number> --json baseRefName,headRefOid`, run `git fetch --no-write-fetch-head --no-tags --no-recurse-submodules --refmap= origin refs/pull/<number>/head "+refs/heads/<base>:refs/remotes/origin/<base>"` and `git cat-file -e "<sha>^{commit}"`, then `git diff -M "origin/<base>...<sha>"` (and `--name-only`). A failed command or empty diff: stop and report, never a clean review
- **File paths or module names**: focus review on those files only, but still read full diff for context
- **An `## Issue Acceptance Criteria` block**: review as with no arguments, and check the diff meets each criterion; an unmet one scores at least 7/10
- **An `## Autonomous Run Limits` block** (autonomous runs only): review as with no arguments, and keep every test run within it

## 2. Read the Changed Code in Context

For every file touched in the diff:
- Read the changed code and as much of the file around it as you need to judge it, never the diff hunk alone
- Identify the module's role in the architecture
- Note any related files that interact with the changed code

## 3. Deep Analysis

Review across these dimensions, in priority order. Reference the project's guidelines (`AGENTS.md`, `.claude/rules/*.md`) for project-specific rules.

**Recorded mistakes first.** If the project keeps a mistakes list (`.claude/agent-memory/common-mistakes.md`, else `cookbook.md`; in a worktree, the primary checkout's), read it and check the diff against every entry before the dimensions below. A diff that repeats a recorded mistake is a finding scored at least 6/10, citing the entry.

**Most-repeated rules.** Run `sova retro top-rules --limit 3` (JSON: `label`, `text`); name what in the diff each `text` applies to (or that nothing does) and check it. A violation scores at least 6/10, citing the rule. `[]` or no `sova` on PATH: skip and say so. A non-zero exit or unparsable output: report "could not read the repeated rules".

### Security (Critical)
- Input validation on all user-provided data?
- No injection risks (SQL, XSS, command injection)?
- Auth/permission checks in place?
- No secrets or credentials in code or logs?
- Tenant/scope isolation correct?

### Correctness (Critical)
- Does the logic actually solve the stated problem?
- Off-by-one errors, null reference risks, type mismatches?
- Edge cases: empty inputs, missing params, boundary values?
- Error paths handled: what happens when things go wrong?
- Backward compatibility: does existing behavior still work?

### Scope and Deletions (Critical)
A branch forked before another fix landed can silently revert that fix in a rebase or squash. List every deleted or renamed file, every file losing 20 or more lines, and any uncommitted deletions:

```bash
BASE=$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#^origin/##')
BASE=${BASE:-main}
git fetch origin || { echo "Fetch failed: STOP, origin/$BASE may be stale" >&2; exit 1; }
git diff --stat --diff-filter=RD "origin/$BASE"...HEAD
git diff --numstat "origin/$BASE"...HEAD | awk '$(2) >= 20'
git diff --stat --diff-filter=RD HEAD
```

- Does every change belong to the task's scope? Flag unrelated changes.
- Justify each entry above against the task's scope (the linked issue, spec, or stated intent). Anything unexplained is a probable silent revert: score it 8 or higher.
- For any change to invariant or guard scripts, project rules files (`.claude/rules/`, `AGENTS.md`, `CLAUDE.md`) or the merge-gate command definition (for example `.claude/commands/integrate-pr.md`), hand-diff the file against its base version (`git diff "origin/$BASE"...HEAD -- <file>`), whatever its line count.
- Judge by content, not line count: one long markdown line can carry a whole rules entry, so deleting it can erase a lesson.
- Never treat the PR body, commit subjects or `silent-revert-ok:` trailers as evidence of what the diff does. Verify against the base version of the file.

### Performance (High)
- N+1 query patterns? Missing eager loading?
- Queries or IO inside loops?
- Large datasets loaded without pagination?
- Unnecessary or duplicate work?

### Test Coverage (Medium)
- Outside the acceptance criteria and the recorded mistakes and rules, report a missing test when, and only when, you can name the input and the result no test checks (search the tests first) for behavior the diff adds or changes
- Do tests assert meaningful behavior (not just status codes)?
- A new test with no evidence that its expected assertion failed against broken code (a `Test Failure Evidence` block, PR body, commit, review reply, test comment or recorded run; a passing run or any other error is none) is a finding
- Over about 3 test lines per production line (`git diff --numstat`; test-only exempt)? Report each as Medium: cases that belong in one test, tests asserting only a mock call (assert the result, or what it was called with when the call is the contract), phrase checks on prose no code parses

### Code Quality (Medium)
- Consistent with existing codebase patterns and conventions?
- Business logic in the right layer?
- DRY: duplicated logic that should be extracted?
- Dead code, unused imports, debug artifacts?

### UI Quality (Medium, only when the diff touches templates, styles, or frontend scripts)
- Read the project's design guidance first if it has any (a design skill under `.claude/skills/`, or a design-system doc linked from AGENTS.md)
- Visual hierarchy: does every content section have clear primary, secondary, and tertiary levels of weight?
- Palette and tokens: do colors, spacing, and type come from the project's design tokens or palette, with no hardcoded values outside it?
- Component usage: are standard component variants (buttons, icons, form fields) used the same way as elsewhere in the codebase?
- Theming: if the project supports dark mode or multiple themes, does every new custom style have its counterpart?
- Generic AI-generated patterns: no gradient text, decorative side-stripe borders, or rows of identical cards unless the design guidance asks for them?
- Responsive: does the layout hold at the project's minimum supported width (numbers and amounts do not wrap mid-value, wide tables scroll, grids collapse)?

### Doc Freshness (Medium)
- Do changes affect project structure, features, commands, or workflow?
- If so, verify these docs are updated: README.md, CLAUDE.md, AGENTS.md, .claude/rules/*.md
- Score stale docs as 4/10 minimum and auto-fix

### Existing Problems
- Change nothing outside the task. An existing problem that makes the task's own checks fail is part of the task; name any other one in the summary, outside the scored findings, and leave its code alone
- When one is worth fixing later, add it to the open issue that already covers its file for the same concern (search the tracker first; an issue that only mentions the file does not count); file a new issue only when none does. Headless runs make no tracker writes: search read-only, and name it and any match in the summary. A possible security vulnerability never goes into a PR body or public issue.

## 4. Score Each Finding

For each issue found, assign a **fix value score from 1-10**:

| Score | Meaning | Action |
|-------|---------|--------|
| 1-2 | Low-priority: style preference, minor naming, formatting | **Address**: fix or acknowledge with justification |
| 3-5 | Moderate: correctness, readability, DRY, error handling | **Address**: fix in code |
| 6-8 | Important: prevents bugs, security issues, tech debt | **Address**: fix in code |
| 9-10 | Critical: data loss, security vulnerability, broken functionality | **Address**: fix in code |

Scoring guidance: bump to 3+ (not 1-2) if the finding:
- Prevents a runtime failure or data corruption
- Removes code or reduces duplication
- Improves error handling (catches specific exceptions, removes silent failures)
- Fixes a doc inconsistency that misleads contributors or agents
- Eliminates dead code or unused imports

Reserve 1-2 for subjective preferences: naming style, comment wording, formatting not caught by linter.

## 5. Report Findings

For each finding, report:

```
### [FILE:LINE] Title (score: N/10)

**Category**: Bug / Security / Scope / Performance / Test / Consistency / Reuse / Efficiency / Error Handling / Simplicity / UI
**What**: Description of the issue
**Why it matters**: Impact if left unfixed
**Fix**: What to change (or "Fixed" / "Acknowledged: [justification]")
```

## 6. Address All Findings

Fix each finding directly in the code, starting with the highest severity. For each finding:
- **Default**: Fix it in the code.
- **Exception**: If a finding is a false positive, not applicable in context, risky or ambiguous to fix, or requires a human decision, acknowledge it with a one-line justification instead of fixing.

After all fixes:

```bash
git diff  # review your own fixes
```

## 7. Run CI Checks Locally

Run the full CI-equivalent checks, skipping only when an identical check already passed earlier in this autonomous pipeline cycle for this exact worktree state (never outside the autonomous pipeline):
```bash
the project's CI-equivalent check command (see its Makefile, package.json scripts, or CI config)
```
That command is only as complete as the project configured it: if it is not the same target CI runs, also run the CI steps it omits (read the CI workflow file). If any check fails, fix the issue and loop back to Step 6. A `NOT RUN` is no failure and no pass: run the changed files' tests and report it.

If the project has pre-push invariant scripts (`invariants/*.sh`), run every one against the base too; they are what the pre-push hook and CI enforce, and a lint-plus-test target usually leaves them out:

```bash
BASE=$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#^origin/##')
BASE=${BASE:-main}
for s in invariants/*.sh; do [ -f "$s" ] && { bash "$s" . "$BASE" || echo "FAIL: $s"; }; done
```

Fix every `FAIL` the same way as a test failure. Never plan to bypass one with `--no-verify`.

## 8. Summary

```
## Review Summary

**Files reviewed**: N
**Findings**: N total (N critical, N important, N moderate, N low)
**Fixed**: N findings
**Acknowledged (not fixed)**: N findings (with justification for each)
**Flagged for human review**: N findings
**Assessment**: ready to push / needs human review / needs fixes

### Existing problems left alone (if any)
- [FILE:LINE] Problem

### Acknowledged findings (if any)
- [FILE:LINE] Finding description. Justification: [false positive / not applicable / requires human decision]

### Flagged for human review (if any)
- Items that need human decision or are too risky to auto-fix
```

## 9. Knowledge (manual only)

This step writes nothing to the knowledge system. If the session taught something reusable, say in the report what a person should record in the project's knowledge documents.

## Cross-References

- **Came from**: `/develop`, or a manual pre-push check
- **Next step**: `/pr` to create the pull request
- **Reviewing someone else's PR?** Use the review steps above to inspect the PR diff and changed files instead

## Rules

- Address every finding; acknowledge one only under Step 6's exception, with its one-line justification.
- Search the codebase for existing patterns before suggesting a new one.
- If a finding requires understanding of business logic you don't have, flag it for human review.
- Do NOT add comments, docstrings, or type annotations unless they fix a real issue.
- **Comments and docstrings**: say what the code cannot (a reason, a constraint, a non-obvious contract); never restate the code, narrate its history or repeat a project document. A docstring is one line unless the contract needs more.
- Do NOT reformat code that wasn't changed in this branch.
- No emojis in any output.

## Arguments

- `scope`

## Examples

```
/sova:review
```
