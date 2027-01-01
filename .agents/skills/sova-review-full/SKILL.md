---
name: sova-review-full
description: "Full pre-push pipeline (simplify changed code, review as senior engineer, organize commits). Run before the `sova-pr` skill."
---

# Full Review Pipeline

Run a complete pre-push quality pipeline: simplify code, review for issues, then organize commits into clean history.

Scope: the arguments provided when this skill is invoked

## Phase 1: Simplify

Follow the `sova-simplify` skill workflow. Review all changed code for opportunities to reduce complexity:

1. Get the diff scope:
   ```bash
   BASE=$(git symbolic-ref --short refs/remotes/origin/HEAD 2>/dev/null | sed 's#^origin/##')
   BASE=${BASE:-main}
   git fetch --quiet origin "$BASE"
   git diff "origin/$BASE"...HEAD --stat
   git diff --cached --stat
   git diff --stat
   ```

2. For each changed file, read the changed code and as much of the file around it as you need to judge it, and check:
   - **Code reuse**: does new code duplicate existing utilities or helpers? Search the codebase.
   - **Over-engineering**: unnecessary abstractions, premature generalization, excessive configurability
   - **Dead code**: unused imports, unreachable branches, commented-out code
   - **Redundancy**: repeated logic that could be a shared helper (only if 3+ occurrences)
   - **Complexity**: can any function be simplified without losing clarity?
   - **Efficiency**: redundant computations, repeated file reads, duplicate API calls

3. Apply simplifications directly. After each change, verify tests still pass (see CLAUDE.md for commands).

4. If no simplifications are needed, state that and move on.

## Phase 2: Review

Follow the `sova-review` skill workflow:

1. Review all changed files for bugs, security, performance, test coverage, consistency and doc freshness. Change nothing outside the task: an existing problem that makes the task's own checks fail is part of the task; name any other one in the summary and leave its code alone.
2. Score each finding (1-10 priority). Address all findings (fix or acknowledge with justification).
3. Run the fast check: `make check-fast`. Fix any failures before proceeding. The full CI-equivalent check runs once, in the `sova-pr` skill.
4. Report findings in the standard review format.

See the `sova-review` skill for the full review checklist and scoring criteria.

## Phase 3: Organize Commits

Follow the `sova-rearrange-commits` skill workflow:

1. Snapshot uncommitted work as a WIP commit and create a backup branch, then soft reset to the fork point (`git merge-base HEAD "origin/$BASE"`), exactly as the `sova-rearrange-commits` skill Step 2 does. Never reset to `origin/$BASE` itself: re-committing this branch's tree on top of a base that moved silently reverts everything the base gained. Never use `git stash`: the stash stack is shared by every worktree and session.
2. Create small, logical, atomic commits in dependency order.
3. Verify: all changes committed, each commit atomic, total diff matches the backup branch.

See the `sova-rearrange-commits` skill for the full commit organization process.

## Phase 4: Summary

```
## Review-Full Summary

**Simplifications**: N changes applied
**Review findings**: N total (N fixed, N acknowledged)
**Commits**: reorganized into N clean commits
**Assessment**: ready to push / needs human review
```

## Workflow Chain

This command orchestrates:
1. Simplify: reduce complexity and duplication
2. the `sova-review` skill: senior-engineer code review with auto-fix
3. the `sova-rearrange-commits` skill: organize into logical commits

After this command completes, run the `sova-pr` skill to create the pull request.

## Cross-References

- **Came from**: the `sova-develop-full` skill (as an alternative to its built-in Phase 2-3) or manual pre-push check
- **Next step**: the `sova-pr` skill to create the pull request

## Rules

- All findings are addressed by default: fix or acknowledge with justification (false positive, not applicable, requires human decision).
- Don't flag things that are correct and clear.
- Do NOT reformat code that wasn't changed in this branch.
- If a simplification or fix is risky, flag it for human review instead of applying.
- Each phase builds on the previous: Phase 2 reviews the state after Phase 1's changes.
- No emojis in any output.
