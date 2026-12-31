---
name: sova-integrate-pr
description: "Full integration pipeline. Verify mergeability, gate silent reverts, wait for CI, merge, clean up. One click from approved PR to done."
---

# Integrate PR

Merge a PR that is already ready, then clean up. Verifies mergeability, checks the replayed commits for silent reverts, merges, audits what actually landed, cleans up branches/worktrees/stashes, closes the linked issue, and runs post-merge cleanup. Replaces the need to run the `sova-after-merge` skill separately. Works for both manual invocation and autonomous agent use.

**This command does not push by default.** A push creates a new head SHA and spends a full CI cycle, which on a ready PR is pure waste and delays the merge by the length of the suite. The PR is expected to arrive here mergeable, with documentation already folded in by the `sova-address-pr` skill. Two things justify a push, both meaning another PR merged into the base branch since this one was last pushed: a real conflict (`mergeable: CONFLICTING`), or, under a strict status-check policy, the branch simply being behind (`UPDATE_REQUIRED`) even with no conflicting lines. Phase 2 resolves either case and is explicit about the cost.

PR: the arguments provided when this skill is invoked

## Instructions

**Shell blocks.** Every fenced block below runs as its own shell invocation: no variable survives from one block to the next, so each block assigns every variable it reads. `<PR_NUMBER>`, `<BASE_BRANCH>`, `<HEAD_BRANCH>` and `<ISSUE_NUMBER>` are filled in from the Phase 1 metadata.

**`sova pr` subcommands** run the mechanical phases. Each prints its evidence, then ends with one verdict line whose first word(s) are the token this command branches on, and exits with that token's code. A line starting `ERROR:` (exit 1) means a lookup failed: never a pass, STOP and report it. Run each as a synchronous foreground call; `sova pr wait-ci` returns within 540 seconds, so give that call a Bash `timeout` of 600000 ms.

**Every STOP records first.** Each STOP below (Phases 1, 1b, 2, 2b, 3, 4, 5 and 6) and every Error Recovery exit, once the PR number is known, runs Phase 8 with `<MERGED_FLAG>` as `--not-merged` and the stop reason as the summary before the run ends; a merge runs it with `--merged` before the Phase 7 report. A stop that skips it leaves the run history with a generic line.

**Primary checkout.** State shared between phases lives in the PRIMARY checkout's `.claude/agent-control/`. The Update subroutine may `cd` into a per-issue worktree, and `.claude/agent-control/` is not mirrored into worktrees, so every block that needs it opens with these two lines (the first is `git rev-parse --git-common-dir`; the `case` maps a linked worktree to its primary checkout):

```bash
COMMON_DIR=$(git rev-parse --git-common-dir 2>/dev/null)
case "$COMMON_DIR" in /*) PRIMARY_ROOT="${COMMON_DIR%/.git}" ;; *) PRIMARY_ROOT="$(git rev-parse --show-toplevel)" ;; esac
```

**Silent-revert guard.** Phase 2b and Phase 6 use the project's silent-revert guard: a script that flags commits silently undoing other work and honours an explicit `SILENT_REVERT_RANGE` (default path `invariants/silent-revert-guard.sh`). If the project's CLAUDE.md or AGENTS.md names a different one, prefix both calls with `SILENT_REVERT_GUARD=<repo-relative path>`. Both run the copy from `origin/<BASE_BRANCH>`, never the PR's own copy, so a PR cannot weaken the check that judges it, and both first prove the guard live with a negative control. Without a guard at that path they print `GATE_SKIPPED` / `AUDIT_SKIPPED` naming the path checked; say so in the Phase 7 report, since a wrong path skips both gates silently otherwise.

### Phase 1: Identify the PR

```bash
echo "::sova-phase::identify"
```

Take the PR number from `the arguments provided when this skill is invoked`; else the current branch's open PR (`gh pr view --json number`); else, on the base branch, `gh pr list --author @me --state open --limit 10` and ask which one (autonomously: stop and report the ambiguity). No PR: stop and report. Then fetch its metadata:

```bash
gh pr view <PR_NUMBER> --json number,title,state,baseRefName,headRefName,reviewDecision
```

**Stop if** the state is `CLOSED`. If it is `MERGED`, skip straight to Phase 6, whose post-merge audit is the only check an out-of-band merge (web UI, another agent, a merge queue) gets.

Resolve the linked issue, if any. On a GitHub project run `sova linked-issues <PR_NUMBER>`: it prints `{"closes": [...], "part_of": [...]}`, the issues a closing keyword names, then the `Part of #N` ones. `<ISSUE_NUMBER>` is the first `closes` entry, else the first `part_of` entry; a bare `#N` is a mention, not a link. On a Jira project it is the ticket key the PR title starts with (`[PROJ-123]`). It never decides what gets closed: Phase 6 does, from the merged body.

**If `closes` is empty and `part_of` is not, say so first**: print the PR's `## Issue` section and warn that merging leaves `#N` open and, unless another open PR links it, triaged (an `agent:ready` one can restart) or the human-only/needs-spec a review took. Merge only if the operator meant it; else edit the section to `Closes #N` and re-run.

Log the review decision but do NOT require approval: invoking this command is the approval, except against a SOVA REVISE or BLOCK verdict (Phase 1b).

### Phase 1b: SOVA Verdict Gate (hard-blocking)

SOVA posts its review as a COMMENT, which GitHub never counts as a block, so `reviewDecision` and green checks say nothing about a REVISE or BLOCK verdict. This gate asks the resolver the dashboard uses (the latest `sova-review` marker for the current head, else the local reviewer handoff naming the same PR and head), and runs before Phase 2, whose push would make the verdict read as stale:

```bash
HEAD=$(gh pr view <PR_NUMBER> --json headRefOid --jq .headRefOid) || HEAD=unknown
VERDICT=$(sova pr-verdict <PR_NUMBER>) || VERDICT=unknown
echo "SOVA_VERDICT $VERDICT head=$HEAD"
```

- **`approve` or `none`**: continue to Phase 2.
- **`revise` or `block`**: STOP. The head has not passed SOVA review; the remedy is the `sova-address-pr` skill (or a re-review once the findings are fixed).
- **`unknown`**: STOP and ask. Do not merge on a verdict nobody could read.
- **Override**: only an explicit `--override-sova-verdict` in `the arguments provided when this skill is invoked` continues past `revise`, `block` or `unknown`. Print `OVERRIDE: merging PR <PR_NUMBER> over SOVA verdict <verdict> on head <HEAD>` first, and repeat it in the Phase 7 report.

### Phase 2: Assess Mergeability (push only when the PR cannot merge as it stands)

The default path is: do not touch the branch, do not push, do not re-run CI. Every push creates a new head SHA and costs a full CI cycle, so it must be justified by GitHub refusing to merge, never by routine hygiene. Reset the push-tracking state file (a file, since Phases 2 to 4 are separate shells), then ask:

```bash
echo "::sova-phase::mergeability"
COMMON_DIR=$(git rev-parse --git-common-dir 2>/dev/null)
case "$COMMON_DIR" in /*) PRIMARY_ROOT="${COMMON_DIR%/.git}" ;; *) PRIMARY_ROOT="$(git rev-parse --show-toplevel)" ;; esac
mkdir -p "$PRIMARY_ROOT/.claude/agent-control"
echo 0 > "$PRIMARY_ROOT/.claude/agent-control/integrate-pushed"
sova pr mergeability <PR_NUMBER>
```

It re-queries `UNKNOWN` up to 5 times, 5 seconds apart, and reads the base branch's strict status-check policy itself.

- **`MERGEABLE`**: nothing to do (also a branch behind its base under a non-strict policy). Do NOT rebase, do NOT push. Go to Phase 2b.
- **`CONFLICTING`**: a PR merged into the base since this one was last pushed and the two diverge on the same lines. Run the Update subroutine; expect real conflicts.
- **`UPDATE_REQUIRED`**: no conflicting lines, but the branch is behind and a strict status-check policy on the base requires an up-to-date branch, so GitHub refuses the merge however green the checks are. Run the Update subroutine; expect a clean rebase. This is a real, unavoidable CI cost, not a hygiene push.
- **`MERGED`**: skip to Phase 6. **`CLOSED`**: STOP.
- **`ERROR:`** (including `mergeable` still `UNKNOWN`): STOP and report; never treat it as mergeable.

#### Update subroutine

Handles both a real conflict (`CONFLICTING`) and a clean-but-stale branch (`UPDATE_REQUIRED`). The rebase step is identical either way; only step 3 has anything to do when there are conflicts.

1. **Get onto the PR branch safely.** Never run `git checkout <HEAD_BRANCH>` in the primary checkout: if a worktree already holds the branch, the checkout fails or leaves uncommitted work that bleeds onto the base branch. Resolve the worktree first:
   ```bash
   echo "::sova-phase::update"
   git fetch origin || { echo "Fetch failed: STOP, refs may be stale" >&2; exit 1; }
   git worktree prune
   git worktree list --porcelain | grep -Fx -B2 "branch refs/heads/<HEAD_BRANCH>" \
     | grep "^worktree " | head -1 | sed 's/^worktree //'
   ```
   If that prints a path, `cd` into it and verify `git branch --show-current` equals `<HEAD_BRANCH>`. If it prints nothing and the current branch already matches, you are in the right place. Otherwise STOP: there is no safe place to rebase.

2. **Rebase**. Save the pre-rebase commit as a ref first, so step 6 (a later shell) can restore the branch once the rebase has completed and `git rebase --abort` no longer can:
   ```bash
   git update-ref "refs/integrate-backup/<PR_NUMBER>" HEAD
   git rebase origin/<BASE_BRANCH>
   ```

3. **Resolve only conflicts you fully understand.** Bounded: at most 5 conflicting commits, at most 3 attempts each. Safe to resolve autonomously: both sides added entries to the same list, import block or registry; both edited the same file in non-overlapping places; the base renamed or moved something this PR also touches, with each side's intent unambiguous; a lockfile or generated file that can be regenerated.

   Resolve a lockfile or generated file in exactly one of two ways: edit the conflicting hunk so both sides' entries survive, or regenerate the file from the rebased manifests with the project's own tool. Never take one side's whole file (`git checkout --ours <file>` or `--theirs <file>`) for any lockfile or generated file the PR changed, even when the conflicting hunk is the PR's only change to it: during a rebase `--ours` is the base, so it silently discards every change the PR made to the file, and `--theirs` keeps the PR's file and silently discards what the base gained since the fork. Step 4b catches a file lost the `--ours` way, but it cannot see the `--theirs` way at all: the file then matches the backup.

   STOP and hand off instead of guessing when both sides changed the same function's behaviour or signature, the conflict spans a semantic decision (which of two implementations wins), or resolving would silently drop a change from either side.

4. After each resolution, `git add <file>` and `git rebase --continue`, then verify `grep -rn "<<<<<<<\|>>>>>>>" <resolved_files>` prints nothing: `git add` clears a file's unmerged entry whether or not the markers were removed.

4b. **Check the rebase did not drop PR content.** Run this once the rebase has completed (also after a clean one), in the PR worktree, before step 5. A conflict resolved by taking one side's whole file leaves no marker and no failing test: the file just vanishes from the PR's diff. The check compares the PR's per-file changed lines at the backup ref with the rebased head, with local git only:
   ```bash
   sova pr dropped-files <PR_NUMBER> <BASE_BRANCH>
   ```
   `DROPPED_FILE_CHECK_PASS`: continue to step 5. Anything else, including no output at all, is a failure: do not repair the file here, follow step 6 and point the user at the `sova-address-pr` skill <PR_NUMBER>. One false alarm remains possible: when the base landed part of the PR's change itself, `SHRUNK` can report lines the base now carries; say so in the handoff when they are visibly in the base.

5. When all commits are replayed, run the project's linter and tests (see CLAUDE.md): the rebase pulled in new base code, so an earlier green result means nothing.

6. **On any failure**: with the rebase still in progress (unresolvable conflict or attempt budget exhausted), `git rebase --abort`. With tests failing, or the dropped-file check failing, after the rebase completed (steps 4b and 5, where `--abort` has nothing to abort and leaves the rebased commits), `git reset --hard "refs/integrate-backup/<PR_NUMBER>"`. Then delete the backup ref (`git update-ref -d "refs/integrate-backup/<PR_NUMBER>"`), stop, and report the conflicting files (for step 4b, the `DROPPED`/`SHRUNK` files it named), pointing the user at the `sova-address-pr` skill <PR_NUMBER>. Never leave the worktree mid-rebase.

7. **Before pushing, fold in any stale documentation for free.** This push is already required, so run the Phase 3 check (steps 1-2 below) right here: a later amend would never reach the head Phase 5 merges. Stage anything stale now (never commit or push it separately). Tracked entries are staged first (`git check-ignore` on a directory can report it ignored though it has tracked descendants), and the ignore check applies only to new files, since some projects keep `.claude/` local-only:
   ```bash
   for p in AGENTS.md README.md docs/ .claude/rules/; do
     [ -n "$(git ls-files -- "$p")" ] && git add -u -- "$p"
     { [ -e "$p" ] && ! git check-ignore -q "$p"; } && git add -A -- "$p"
   done
   ```

   Then amend anything staged into this commit and push once:
   ```bash
   COMMON_DIR=$(git rev-parse --git-common-dir 2>/dev/null)
   case "$COMMON_DIR" in /*) PRIMARY_ROOT="${COMMON_DIR%/.git}" ;; *) PRIMARY_ROOT="$(git rev-parse --show-toplevel)" ;; esac
   if ! git diff --cached --quiet; then
     git commit --amend --no-edit
   fi
   git push --force-with-lease && echo 1 > "$PRIMARY_ROOT/.claude/agent-control/integrate-pushed" \
     && git update-ref -d "refs/integrate-backup/<PR_NUMBER>"
   ```
   **Stop if the push fails** (branch protection, permissions) and report. Phase 3 then sees `1` and skips: the check already ran here.

8. **Return to the primary checkout** before continuing; every later phase assumes it:
   ```bash
   COMMON_DIR=$(git rev-parse --git-common-dir 2>/dev/null)
   case "$COMMON_DIR" in /*) PRIMARY_ROOT="${COMMON_DIR%/.git}" ;; *) PRIMARY_ROOT="$(git rev-parse --show-toplevel)" ;; esac
   cd "$PRIMARY_ROOT"
   ```

### Phase 2b: Silent-Revert Trial Merge Gate (hard-blocking)

A clean merge can still drop work: a branch forked before a later base commit can carry a stale file over newer content. This gate runs the guard locally, on what Phase 5 lands on the current base tip. Only a certain direct (unqueued) rebase merge (`merge_method` rebase, or `auto` where nothing else is allowed) of a PR without merge commits is replayed commit by commit; an unresolvable `auto` ends GATE_ERROR (set `integration.merge_method`); everything else is judged as one merged result titled with the PR title plus the PR's `silent-revert-ok:` lines (git 2.38 or later, else the rebase replay with a note). There the title's one scope must cover every file the PR deletes from.

**Hard-blocking, with no override flag**: these reverts are invisible, so a bypass would defeat it.

```bash
echo "::sova-phase::revert-gate"
sova pr revert-gate <PR_NUMBER>
```

- **`GATE_PASS <sha>`** or **`GATE_SKIPPED`**: continue to Phase 3. Record which, and the replay line printed above it, for the Phase 7 report, and keep the gated `<sha>`: Phase 5 merges only that exact head.
- **`GATE_CONFLICT`** (merged result): the base moved since Phase 2. Stop and report. Re-running the `sova-integrate-pr` skill <PR_NUMBER> sees `CONFLICTING` and routes through the Update subroutine.
- **`GATE_REPLAY_CONFLICT`** (rebase replay): the commits do not replay cleanly, though GitHub (which computes `mergeable` for a merge) may call the PR mergeable: do not report it as unmergeable or suggest simply re-running. With replay `rebase`, Phase 5's rebase merge fails on these same commits: the remedy is to rebase `<HEAD_BRANCH>` onto `origin/<BASE_BRANCH>`, resolve, push, and re-run. With `rebase-fallback`, old git (before 2.38) may cause it: upgrading judges the merged result.
- **`GUARD_NOT_LIVE`**: STOP. The base branch's guard passes anything, so neither this gate nor the Phase 6 audit can be trusted. Report it as a defect in the guard.
- **`GATE_FAIL`**: STOP before Phase 3. Report the guard's output verbatim and the fix: drop or amend the offending commit, or for an intentional cross-scope deletion add `silent-revert-ok: <reason>`, then let the `sova-pr` skill re-push.
- **`GATE_TITLE_SCOPE: <scope>; run: gh pr edit ...`**: STOP as for `GATE_FAIL`. Only the title's scope misses the merge's deletions: the PR's own commits pass, and the merge passes under the suggested title. Give the user the printed command (on a token scope error use `gh api -X PATCH repos/<OWNER>/<REPO>/pulls/<PR_NUMBER> -f title='<title>'`), then re-run the `sova-integrate-pr` skill <PR_NUMBER>; never edit the title.
- **`GATE_ERROR`**: STOP and report the error; nothing was checked.

### Phase 3: Documentation (verify; do not push on its own)

Documentation freshness belongs to the `sova-address-pr` skill and the `sova-review` skill; this phase only verifies they did their job and never creates a head SHA of its own. **Skip this phase entirely if Phase 2 already pushed** (the state file reads `1`: step 7 already ran the check):
```bash
echo "::sova-phase::docs"
COMMON_DIR=$(git rev-parse --git-common-dir 2>/dev/null)
case "$COMMON_DIR" in /*) PRIMARY_ROOT="${COMMON_DIR%/.git}" ;; *) PRIMARY_ROOT="$(git rev-parse --show-toplevel)" ;; esac
PUSHED=$(cat "$PRIMARY_ROOT/.claude/agent-control/integrate-pushed" 2>/dev/null || echo 0)
echo "PUSHED=$PUSHED"
```

Only when `PUSHED` is `0` (it never records review learnings: a person runs the `sova-ingest-review` skill):

1. **Check documentation counts**: run the verification commands (test count, service count, router count) and compare against `AGENTS.md`, `README.md` and the vision or roadmap doc they link.

2. **Act on the result**:
   - **Nothing stale**: continue to Phase 4, the expected outcome.
   - **Stale**: do NOT amend and do NOT push. Queue it for the next branch in the PRIMARY checkout, so it survives this PR's cleanup: `mkdir -p "$PRIMARY_ROOT/.claude/agent-control"` (resolving `PRIMARY_ROOT` as above), then append this block to `$PRIMARY_ROOT/.claude/agent-control/pending-docs.md` with a file-editing tool, not a shell heredoc (agent text may hold a line reading `EOF`):
     ```
     ## From PR #<PR_NUMBER> (<DATE>)
     <the count corrections for tracked files, verbatim>
     ```
     the `sova-address-pr` skill drains this queue at the start of its next run and folds it into that branch's commits. Report the queued items in Phase 7.
   - **Override**: `--with-docs` in `the arguments provided when this skill is invoked` means the user accepted the extra CI cycle: amend and push directly, then re-run Phase 2b (the head changed):
     ```bash
     COMMON_DIR=$(git rev-parse --git-common-dir 2>/dev/null)
     case "$COMMON_DIR" in /*) PRIMARY_ROOT="${COMMON_DIR%/.git}" ;; *) PRIMARY_ROOT="$(git rev-parse --show-toplevel)" ;; esac
     for p in AGENTS.md README.md docs/ .claude/rules/; do
       [ -n "$(git ls-files -- "$p")" ] && git add -u -- "$p"
       { [ -e "$p" ] && ! git check-ignore -q "$p"; } && git add -A -- "$p"
     done
     if ! git diff --cached --quiet; then
       git commit --amend --no-edit
       git push --force-with-lease && echo 1 > "$PRIMARY_ROOT/.claude/agent-control/integrate-pushed"
     fi
     ```

### Phase 4: Wait for CI

```bash
echo "::sova-phase::ci-wait"
sova pr wait-ci <PR_NUMBER>
```

It reads the checks of the PR's head SHA. With `ci.full_suite_label` set and missing on the PR, it adds that label, and only the runs this starts decide, a workflow without a required check in full; if path filters skip every changed file, no run is due. When the base branch's rulesets name required checks, those names plus the ones `gh pr checks --required` reports decide: every one must register as `pass` or `skipping`, and other checks (review bots) never block. With no ruleset names, every check decides.

- **`CI PASSED`** or **`NO CI TRIGGERED`** with no `missing` line (say so): `<GATED_SHA>` is the `GATE_PASS` head, else this line's head (gate skipped), never a fresh lookup. Run `sova pr change-requests <PR_NUMBER> --head <GATED_SHA>`; it dismisses stale bot change requests (earlier commit, that bot has no open finding) only if nothing else blocks and CI passed or never ran. `NO_CHANGE_REQUESTS`, `STALE_DISMISSED` (report): Phase 5. `CHANGES_REQUESTED`: stop, hand off to the `sova-address-pr` skill. `HEAD_CHANGED`: re-run from Phase 1. `CI_NOT_PASSED`, `DISMISS_FAILED`: stop.
- **`NO CI TRIGGERED`** after a `missing` line: stop and report it as for `CI PENDING`.
- **`CI PENDING`** or **`NO CHECKS`**: run the same call again: up to 4 calls while checks are still pending (a full run can outlast two), else 2. Then stop and report, naming any required check listed as not registered.
- **`CI FAILED`** or **`CI CANCELED`**: gather evidence with `sova pr wait-ci <PR_NUMBER> --failure-logs` (the project's `.claude/scripts/ci-failures.sh` hook when executable, else the GitHub Actions failed-step logs), then analyze it briefly. Retry only after reading actual failure text and confirming an infrastructure or flaky cause (network timeouts, resource limits, unrelated tests): `gh run rerun <run_id> --failed`, then run the wait once more; on a second failure, stop with the diagnosis. If it ends `NO EVIDENCE`, stop and report the failed checks and links without retrying. For real code issues, stop and report the diagnosis.

### Phase 5: Merge

```bash
echo "::sova-phase::merge"
sova pr merge <PR_NUMBER> --match-head <GATED_SHA> --issue "<ISSUE_NUMBER or empty>"
```

`<GATED_SHA>` is Phase 4's.

- **`MERGED`**: go to Phase 6.
- **`ENQUEUED`**: the queue merges it. Report the PR as enqueued, run Phase 8 with `--not-merged`, and stop; re-running the `sova-integrate-pr` skill after the queue merges it cleans up.
- **`HEAD_CHANGED`**: the head moved after the gate. Re-run the `sova-integrate-pr` skill <PR_NUMBER> from Phase 1 so the verdict gate checks the new head; never send the user to the UI.
- **`POLICY_BLOCKED`**: a ruleset blocks CLI merges, and every method fails the same way. Do not retry another method. While `gh pr view <PR_NUMBER> --json headRefOid --jq .headRefOid` still prints `<GATED_SHA>`, ask the user to merge with the GitHub UI button, then re-run the `sova-integrate-pr` skill <PR_NUMBER>; Phase 1 sees `MERGED` and cleans up. A different head: re-run from Phase 1, never the UI.
- **`MAIN_RED`**: main is red; stop and report the issue the verdict names. Add `--allow-red-main` only when the user says this PR fixes main or to merge anyway: never on your own, never unattended.
- **`MERGE_FAILED <reason>`**: stop and report the reason. `title invalid`: the output names the failing part and the allowed values; never rewrite the title, the user runs `gh pr edit <PR_NUMBER> --title "..."` and re-runs. `the title could not be checked`: never suggest a title edit. Otherwise report what blocks the merge.

### Phase 6: Post-Merge Cleanup (incorporates the `sova-after-merge` skill)

**Post-merge silent-revert audit (non-skippable backstop).** It judges what the merge actually landed, from GitHub's own merge record: a merge commit as its first-parent diff, one PR commit as itself, a rebase merge by matching subjects, a squash by its `(#<PR_NUMBER>)` subject, and anything else as the wider window with a note. Run it from the primary checkout:

```bash
echo "::sova-phase::cleanup"
COMMON_DIR=$(git rev-parse --git-common-dir 2>/dev/null)
case "$COMMON_DIR" in /*) cd "${COMMON_DIR%/.git}" ;; esac
sova pr revert-audit <PR_NUMBER>
```

**Unless it printed `AUDIT_PASS` or `AUDIT_SKIPPED`, stop here.** Do not delete branches, remove worktrees or close the issue: they may be needed to investigate. For `AUDIT_UNRESOLVED` and `GUARD_NOT_LIVE`, report that the merge was not audited and must be checked by hand. For `AUDIT_FAIL`, never auto-revert (a last known-good SHA per flagged file is a judgment call): report the guard's output verbatim and hand the operator the restore recipe, for a fresh branch and PR: `git log --oneline -- <file>` to find the last good commit, `git show <good-sha>:<file> > <file>` to restore it.

**If the audit passed or was skipped**, clean up:

```bash
sova pr post-merge <PR_NUMBER>
```

It syncs the primary checkout to `<BASE_BRANCH>`, removes this PR's worktrees without `--force` (a dirty one is kept and named), deletes the local branch and, unless the PR is from a fork or `delete_branch` is false, the remote branch, applies the linked issues through the code behind `sova linked-issues <PR_NUMBER> --apply` (a closing-keyword issue moves to `post_merge_state` and loses `agent:in-review`, `agent:in-progress`, `sova:revise` and `sova:block`; a `Part of #N` issue stays open, back to triaged or a Phase 1 hold), lists stashes naming the branch (never drop one without confirmation), and runs the issue-aware `sova cleanup --all`. It prints one `OK`, `KEPT`, `SKIPPED` or `FAILED` line per action; a `FAILED` line exits non-zero but never stops the other actions, except `FAILED other actions`: the new process on the pulled code did not start or died, so fix the error it names or printed above it and rerun. Report every line in Phase 7; never close or relabel an issue by hand instead.

On a Jira project, transition the ticket through the Jira REST API (settings from the config loader's `cfg.task_source`; never print `jira_api_token`): "done" to Done, Closed, Resolved or Close; "on_qa" to On QA, QA, Verification or Ready for QA plus the `agent:on-qa` label; `jira_state_transitions` overrides the names; with no match, warn and skip.

Then record which recorded rules the review findings repeat (read by `sova retro report`); a failure is reported and never stops cleanup:

```bash
sova retro record <PR_NUMBER> || echo "FAILED: sova retro record <PR_NUMBER>" >&2
```

### Phase 7: Report

Record the closing summary (Phase 8, `<MERGED_FLAG>` as the merge outcome) **before** printing the report: a headless run can end its turn after the report text, which would skip a block placed after it.

```bash
echo "::sova-phase::report"
```

Output a concise summary covering:

- PR number, title, and base branch it was merged into
- Whether a rebase was needed, and if so which conflicts were resolved
- Whether anything was pushed, and why (a push means a CI cycle was spent, so it must be accounted for)
- Silent-revert checks: the Phase 2b and Phase 6 verdicts (pass, or skipped with the path checked), which replay Phase 2b used (rebase, merged, or rebase-fallback), and how Phase 6 classified the landing, including any wide-window note
- CI status (passed, retried, or skipped because nothing was re-pushed)
- Cleanup and linked issues: every line `sova pr post-merge` printed, including anything kept and why
- Review retro: the line `sova retro record` printed, or its failure
- Documentation: "already captured" or the items queued to `.claude/agent-control/pending-docs.md` for the next branch
- **Manual post-merge actions** (omit if none apply), derived from `gh pr diff <PR_NUMBER> --name-only`:
  - service or unit files (systemd units, launchd plists, cron entries): install, reload and restart on the host, since the running copy is not the repo copy
  - services deployed outside the main pipeline: manual rebuild and redeploy
  - new keys in env templates (`*.env.example`): update the host env files
  - any infrastructure change: the check that verifies the outcome on the host, since a merged PR is not proof it is live

### Phase 8: Record the closing summary

The run history shows one line as this run's result: write it in plain words, for example `Merged PR #524, issue closed`, or what stopped the merge, and `<MERGED_FLAG>` as `--merged` only when this run merged the PR, else `--not-merged`. This block runs on **every** exit once the PR is known: a stop in Phase 1, 1b, 2, 2b or any later phase (a gate, a conflict, a closed PR, a red CI) runs it first with `--not-merged` and the stop reason as the summary, then ends the run. It merges into the handoff file; only `--merged` clears its next actions. `<ISSUE_NUMBER or empty>` is the linked issue, empty for a PR with none. Put the summary between the quoted `SUMMARY` lines exactly as written: the delimiter is quoted so backticks, `$` and quotes in it are never interpreted by the shell, and never move it into a shell argument.:

```bash
sova handoff-summary --source command:integrate-pr --issue "<ISSUE_NUMBER or empty>" --pr <PR_NUMBER> <MERGED_FLAG> <<'SUMMARY'
<SUMMARY>
SUMMARY
```

## Error Recovery

When the pipeline stops at any phase, run Phase 8 first (`--not-merged`, the stop reason as the summary), then report which phase failed, the specific error, and what to do next. The user can fix it and re-run the `sova-integrate-pr` skill <PR_NUMBER>: the command is idempotent and picks up where it left off (already merged: it goes to cleanup and the post-merge audit).

## Cross-References

- **Replaces**: the `sova-after-merge` skill (cleanup), built into Phase 6
- **Documentation happens upstream**: the `sova-address-pr` skill folds it into the branch; this command only verifies and queues what was missed.
- **Before this**: the `sova-review-full` skill or the `sova-address-pr` skill to prepare the PR
- **Next**: the `sova-find-task` skill or the `sova-standup` skill to pick up the next task

## Rules

- Stop between phases only on a hard failure; run `sova pr` in the foreground
- **Never push unless GitHub refuses to merge the PR as it stands.** The only justification is `mergeable: CONFLICTING` (or `BEHIND` under a strict status-check policy). Documentation and doc-count drift are never a reason to push from this command: queue them for the next branch instead.
- **Never skip Phase 2b or the Phase 6 audit when the project has a guard.** Both are hard-blocking with no override flag, even under `--with-docs`. A guard that passes the negative control is not live: stop.
- Merge with `integration.merge_method` (`auto`: the repository's sole method; several is `MERGE_FAILED`, unreadable `ERROR`)
- Handle merge queue when detected or configured
- Use `--force-with-lease` for pushes, never `--force`
- Never swallow a failed branch or worktree deletion with `|| true`: report what was kept and why
- NEVER use emojis in any output
