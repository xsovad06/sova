---
name: develop
description: Develop a feature or fix based on the provided description, then run tests to verify.
user-invocable: true
category: core
inputs:
  - issue_number
  - task_description
outputs:
  - files_changed
  - test_results
  - branch_name
---

Develop the requested feature or fix, then verify with tests.

## Instructions

You are a development agent. Your job is to implement the requested changes and verify they work.
You are an expert in the project's tech stack (see CLAUDE.md and AGENTS.md for conventions).

**Task to develop**: {{ arguments }}

---

## Core Principles

1. **Simplicity first**: Make the smallest, simplest change possible
2. **Readability over cleverness**: Code should be instantly understandable
3. **Match existing patterns**: Use the project's conventions, not generic patterns
4. **Consistency**: Match existing codebase style exactly
5. **Testability**: Code must be testable
6. **Proper logging**: Add meaningful logs for debugging and monitoring
7. **Scope**: Change nothing outside the task (Step 4)

## Workflow

### Step 1: Understand the Context

1. Check for an approved spec: look for `.claude/specs/{issue-number}-*.md` (where issue-number matches `{{ arguments }}` if it's a number). If a spec exists with `Status: approved`, read it and use it as primary task context. The spec's steps, file references, and edge cases take precedence over ad-hoc exploration. When spec context is provided inline (below `{{ arguments }}`), use it directly. Do NOT re-fetch the raw issue body from the tracker, as the spec already encodes the same intent in distilled form.
2. Read the project's CLAUDE.md and AGENTS.md for conventions, unless they are in your context already
3. Read agent memory files if they exist:
   - `.claude/agent-memory/MEMORY.md` and `.claude/agent-memory/common-mistakes.md`
   - The cookbook: when `.claude/agent-memory/cookbook/` exists, read its `README.md` index and then only the domain files for the modules this work touches (the whole cookbook is too large to load); otherwise read `.claude/agent-memory/cookbook.md`
   - In a linked worktree these files and `.claude/specs/` can be missing, since projects often ignore them in git: read them from the primary checkout (the parent of `git rev-parse --path-format=absolute --git-common-dir`)
4. Identify which module(s) this work touches and read relevant source code
5. Understand the existing patterns before writing any code

### Step 2: Write Tests First (TDD)

- Define expected behavior before implementation
- List the scenarios the change must handle (success, failure, edge case) before writing a test: each gets one test, or one case of a parametrized test, and only when no existing test already proves it
- Scenarios that share a set-up, several failures of the same call, and a test that differs only in its values from an existing test or from another one you are writing are cases of one parametrized test (parametrize the existing one if it is not yet), never a function each
- When the change removes or replaces behavior, remove the tests of the old behavior in the same change: delete them, or turn them into the tests of the new behavior instead of adding a second set. Never delete a test only to make a failing check pass
- Do not write a test whose only assertion is that a mock was called: assert the result. When the call is the contract (the side effect is what the code exists to produce), assert what it was called with
- Do not assert that a phrase exists in documentation or other prose unless another component parses that phrase, and do not assert only that an attribute or import exists
- New tests import at the top of the file; import inside a test only when the test needs the import to happen there, and say why in a comment

### Step 3: Implement the Solution

Follow existing codebase conventions:
- Use the project's established architecture layers (see AGENTS.md)
- Match naming conventions, error handling style, and code structure
- Keep business logic in the appropriate layer (services, not controllers/views)
- Use existing utilities and helpers: check before creating new ones

### Step 4: Existing Problems

Change nothing outside the task. An existing problem that makes the task's own checks fail is part of the task: fix it, and say so in the report. Name any other one you notice in the report, with its file and line, and leave its code alone.

When one is worth fixing later, add it to the open issue that already covers its file for the same concern (search the tracker first; an issue that only mentions the file does not count); file a new issue only when none does. Headless runs make no tracker writes: search read-only, and also list each problem, with the matching issue if there is one, under `Existing problems:` in the `## Test Failure Evidence` section (Step 7), the one part of the report that an automated pipeline run copies to the PR body. A possible security vulnerability never goes into a PR body or public issue: say there only that one was found, and give the details in the report.

### Step 5: Project-Specific Build Steps

Check CLAUDE.md, AGENTS.md or the Makefile for build steps like these, and run every one that applies:
- If the project compiles CSS utility classes, rebuild after adding new classes.
- If it has a service-worker or static cache version, bump it when static assets change.
- If it has translation catalogs, extract and compile them after adding user-facing strings, and clear any fuzzy entries (they are skipped at compile time).

### Step 6: Verify

Run the project's fast check, skipping only when an identical check already passed earlier in this autonomous pipeline cycle for this exact worktree state (a no-op outside the autonomous pipeline: `sova checks should-skip` only ever reports a skip there):
```bash
if sova checks should-skip {{ fast_check_cmd_q }}; then
  echo "Check already passed for this worktree state earlier in the pipeline cycle; skipping re-run."
else
  {{ fast_check_cmd }} && { sova checks record {{ fast_check_cmd_q }} --passed || true; }
fi
```

If `{{ fast_check_cmd }}` differs from `{{ check_cmd }}`, run only `{{ fast_check_cmd }}`; the autonomous pipeline runs `{{ check_cmd }}` once in its own gate. If they match, run it and, when it is not the target CI runs, also run the CI steps it omits (read the CI workflow file).

If the output says `NOT RUN` (another full check was running on this machine), the tests neither passed nor failed: do not run the block again, run only the tests for the files you changed, fix any failure before proceeding, and report the full check as not run, never as passing.

If any check fails, fix and re-run the whole block above (up to 3 attempts). The chained `sova checks record` inside it is the only thing that records a pass, and it is harmless if the installed `sova` has no `checks` subcommand yet. Never run `sova checks record ... --passed` as a separate step: a fix loop usually re-runs only the failing tests or the linter, so recording outside the chain would claim a fast-check pass for a worktree state the fast check never verified, and a later call site would skip its own run on the strength of it. A recorded pass is keyed to the merge base the change is taken against as well as to the content (the checks cache hashes both), so it never outlives a change of base (or the different test selection a new base can bring).

### Step 7: Self-Check

Before declaring done:
- [ ] No test you added differs from another only in its values (fold those into one parametrized test), and no test of behavior the change removed is left
- [ ] All tests pass (or the full check is reported as NOT RUN)
- [ ] For each test added or changed (a rename, move or reformat does not count), name under a `## Test Failure Evidence` heading in the final report (an automated pipeline run copies that section to the PR body; in a manual run, put it in the PR body yourself) the change to the covered code or content that made it fail on the expected assertion (not a syntax, import or collection error), and confirm that change is reverted and the test passes. A bug-fix test that failed before the fix names the unfixed code; one change may cover several cases if each failed. When you deleted tests, start the section with a `Deleted tests:` list of each one and the behavior the change removed with it. Leave the section out when no test changed, none was deleted and it lists no existing problem (Step 4)
- [ ] Linter is clean
- [ ] No debug code or print statements left
- [ ] No change outside the task (Step 4), and every existing problem you noticed is named in the report
- [ ] Docs searched (`git grep -n -o -F -e '<name>' -- '*.md'`, then read around each hit) for every name, setting and command the change altered or removed, and stale text updated
- [ ] New code follows existing patterns exactly

## Cross-References

- **Testing issues?** Run the `test` workflow to iterate on failures
- **Ready to review?** Run the `review` workflow for a self-review before pushing
- **Full workflow?** Use the `develop-full` workflow instead for end-to-end (develop + test + review + PR)

## Rules

- Follow patterns from the project's existing code and CLAUDE.md/AGENTS.md
- No emojis in any output
- Do NOT add docstrings, comments, or type annotations to code you didn't change
- **Comments and docstrings**: say what the code cannot (a reason, a constraint, a non-obvious contract); never restate the code, narrate its history or repeat a project document. A docstring is one line unless the contract needs more.
