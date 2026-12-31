---
description: Run tests and linter for the current project until all issues are fixed.
argument-hint: "<project_dir>"
example: "/sova:test"
category: core
inputs:
  - project_dir
outputs:
  - test_results
  - lint_results
---

## Name
sova:test

## Synopsis
```
/sova:test <project_dir>
```

## Description

Run tests and linter for the current project until all issues are fixed.

## Implementation

# Test Runner

Run tests and linter, fixing issues iteratively until everything passes.

## Instructions

### Step 1: Identify the Scope

Determine what to test from `$ARGUMENTS` or the current directory.
If unclear, check `git diff --name-only` to see which modules have changes.

### Step 2: Run Linter

Run the project's lint command: `the project's lint command (see its Makefile, package.json scripts, or CI config)`

If linter fails:
- Analyze the errors
- Fix the code issues
- Re-run until it passes

### Step 3: Run Tests

Run the project's test command: `the project's test command (see its Makefile, package.json scripts, or CI config)`

If tests fail:
- Analyze the test failures
- Fix the code or tests as needed
- Re-run the failed tests until they pass, then the whole command once
- Before naming the commit that broke a test, run the test alone, in the full suite and on an older commit: a result that differs depends on state, not on a commit

### Step 4: Scout Check

While fixing test or lint failures, scan each touched file for pre-existing
issues: flaky test patterns, stale imports, dead code. Fix them alongside the
failures. Keep scout fixes small and low-risk.

### Step 5: Iterate

Repeat Steps 2-4 until both linter and tests pass completely.

## Cross-References

- **After tests pass**: Run `/review` to self-review before pushing
- **Full workflow**: For the complete develop-test-review-pr cycle, run `/develop`, `/test`, `/review`, and `/pr` in sequence

## Rules

- Always fix linter issues before running tests
- After fixing issues, re-run to verify the fix
- Continue iterating until both pass
- Report final status when everything is green
- Never commit in a worktree while its test suite is running: a HEAD that moves mid-run can fail tests that have no defect
- NEVER use emojis in any output

## Arguments

- `project_dir`

## Examples

```
/sova:test
```
