---
name: simplify
description: Review changed code for reuse, quality, and efficiency, then fix any issues found.
user-invocable: true
category: core
---

# Simplify

Review all changed code for opportunities to reduce complexity, eliminate duplication, and improve quality.

Scope: $ARGUMENTS

## Instructions

### Step 1: Get the Diff Scope

Compare against the fork point with the remote base (three dots), not a local `main`: two dots against a stale or moved base also lists the base's own newer commits as if this branch made them.

```bash
BASE=$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#^origin/##')
BASE=${BASE:-main}
git fetch --quiet origin "$BASE"
git diff "origin/$BASE"...HEAD --stat
git diff --cached --stat
git diff --stat
```

### Step 2: Review Each Changed File

For each changed file, read the changed code and as much of the file around it as you need to judge it, and check:

- **Code reuse**: does new code duplicate existing utilities or helpers? Search the codebase for similar patterns.
- **Over-engineering**: unnecessary abstractions, premature generalization, excessive configurability for one-time operations.
- **Dead code**: unused imports, unreachable branches, commented-out code.
- **Redundancy**: repeated logic that could be a shared helper (only if 3+ occurrences).
- **Complexity**: can any function be simplified without losing clarity?
- **Efficiency**: redundant computations, repeated file reads, duplicate API calls.
- **Naming**: unclear variable or function names that could be more descriptive.

### Step 3: Apply Simplifications

Apply each simplification directly. After changes, verify tests still pass with the project's fast check, skipping only when an identical check already passed earlier in this autonomous pipeline cycle for this exact worktree state (a no-op outside the autonomous pipeline: `sova checks should-skip` only ever reports a skip there). Here that can only happen when no simplification was applied, since any edit changes the state the skip is keyed to:

```bash
if sova checks should-skip {{ fast_check_cmd_q }}; then
  echo "Check already passed for this worktree state earlier in the pipeline cycle; skipping re-run."
else
  {{ fast_check_cmd }} && { sova checks record {{ fast_check_cmd_q }} --passed || true; }
fi
```

If `{{ fast_check_cmd }}` differs from `{{ check_cmd }}`, run only `{{ fast_check_cmd }}`; the autonomous pipeline runs `{{ check_cmd }}` once in its own gate. If they match, run it and, when it is not the target CI runs, also run the CI steps it omits (read the CI workflow file).

If the output says `NOT RUN` (another full check was running on this machine), the tests neither passed nor failed: do not run the block again, run only the tests for the files you changed, fix any failure before proceeding, and report the full check as not run, never as passing.

If a simplification is risky, skip it. Only apply safe, clear improvements.

### Step 4: Summary

If no simplifications are needed, state that explicitly.

If changes were made, summarize:

```
## Simplification Summary

**Changes applied**: N
- [brief description of each change]

**Tests**: passing / failing (which) / NOT RUN (full check deferred; targeted tests: result)
```

Write `passing` only when the check in Step 3 passed or was skipped as already passed for this exact state.

## Rules

- Do NOT reformat code that was not changed in this branch.
- Do NOT add docstrings, comments, or type annotations to unchanged code.
- **Comments and docstrings**: say what the code cannot (a reason, a constraint, a non-obvious contract); never restate the code, narrate its history or repeat a project document. A docstring is one line unless the contract needs more.
- Do NOT create abstractions for fewer than 3 occurrences.
- Do NOT add error handling for scenarios that cannot happen.
- Three similar lines of code is better than a premature abstraction.
- No emojis in any output.
