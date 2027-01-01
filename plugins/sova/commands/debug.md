---
description: Systematic debugging workflow (reproduce, locate, diagnose, fix, verify, prevent).
argument-hint: "<issue_description>"
example: "/sova:debug Login returns 500 when the email has a plus sign"
category: meta
inputs:
  - issue_description
outputs:
  - root_cause
  - fix_applied
---

## Name
sova:debug

## Synopsis
```
/sova:debug <issue_description>
```

## Description

Systematic debugging workflow (reproduce, locate, diagnose, fix, verify, prevent).

## Implementation

# Systematic Debugging

Debug an issue in the project.

**Problem description**: $ARGUMENTS

## Workflow

### 1. Reproduce
- Understand the problem from the description
- Check application logs for errors
- Try to reproduce the issue (via test, curl, or browser)
- If the issue is unclear, ask the user for more details

### 2. Locate
- Identify the relevant code path (URL -> view/controller -> service -> model)
- Read the relevant source files to understand the flow
- Check recent changes with `git log --oneline -10` and `git diff`: was something recently changed?
- Search for related error messages in the codebase

### 3. Diagnose
- Trace the execution flow from entry point to the error
- Identify the root cause, not just the symptom
- Before naming the commit that broke a test, run the test alone, in the full suite and on an older commit
- Check common issues:
  - Missing migrations or schema changes
  - Import errors / circular imports
  - Configuration mismatches between environments
  - Authentication/permission issues
  - Database constraint violations
  - Race conditions or state management bugs

### 4. Fix
- Apply the minimal fix that addresses the root cause
- Do not introduce workarounds: fix the actual problem
- If the fix touches multiple files, explain the connection
- **Stay in scope**: change nothing outside the task. An existing problem that makes the task's own checks fail is part of the task; name any other one in your answer and leave its code alone.

### 5. Verify
- Reproduce the original issue in a test that fails without the fix and passes with it: put the case into an existing test of that code and keep what it already asserts; write a new test function only when no existing test has the set-up
- Run the project's test suite (see CLAUDE.md for commands)
- Check that no regressions were introduced
- Verify application logs are clean

### 6. Prevent
- If this bug class could recur, suggest what would catch it (a case in an existing test, a lint rule, a CI check), not a second test of the same bug
- If it was caused by a missing convention, suggest updating AGENTS.md or project guidelines

## Cross-References

- **Need to run tests?** Run `/test` to iterate on failures
- **Want a review of the fix?** Run `/review` before pushing

## Rules

- No emojis in any output
- Focus on root cause, not symptoms

## Arguments

- `issue_description`

## Examples

```
/sova:debug Login returns 500 when the email has a plus sign
```
