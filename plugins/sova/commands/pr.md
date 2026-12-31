---
description: Create a pull request with the standard template, analyzing all commits and changes on the current branch.
argument-hint: "<issue_reference>"
example: "/sova:pr"
category: core
inputs:
  - issue_reference
outputs:
  - pr_number
  - pr_url
---

## Name
sova:pr

## Synopsis
```
/sova:pr <issue_reference>
```

## Description

Create a pull request with the standard template, analyzing all commits and changes on the current branch.

## Implementation

# Create Pull Request

Create a pull request for the current branch using the project's standard PR template.

## Instructions

1. **Resolve the base branch and fetch** (do not rebase yet: step 3 decides whether rebasing is safe for this PR). Never assume `main`: the base lookup below prints the PR's base, or the repository default only when the branch has no PR yet, and aborts on any other failure (auth, network) instead of guessing. Every shell block is a fresh shell, so each block that uses `BASE` re-assigns it first with the same line:
   ```bash
   BASE=$(gh pr view --json baseRefName --jq .baseRefName 2>&1) || { case "$BASE" in *"no pull requests found"*) BASE=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name) ;; *) echo "Unable to resolve the base branch: $BASE" >&2; exit 1 ;; esac; }
   [ -n "$BASE" ] || { echo "Unable to resolve the base branch" >&2; exit 1; }
   git fetch origin || { echo "Fetch failed: STOP, origin/$BASE may be stale" >&2; exit 1; }
   echo "Base branch: $BASE"
   ```
   - **Never check out the base branch**: in a linked worktree it is usually checked out elsewhere, so `git checkout "$BASE"` fails. Rebase onto the remote-tracking ref instead.
   - **Verify the GitHub account**: `gh auth status` must show the account the project configures as its GitHub user (for SOVA projects, `sova config get github_user` prints it). Otherwise `--assignee @me` in step 11 assigns the wrong user and later thread writes fail with FORBIDDEN. If it differs, never change the machine's active account, which other sessions and projects use: start every later shell block that calls `gh`, `git fetch` or `git push` (git's `gh` credential helper reads the token too) with `GH_TOKEN=$(gh auth token --user "<github_user>") || exit 1; export GH_TOKEN`. If that finds no token, STOP and tell the user to log in to that account with `gh auth login`. Never print the token.

2. **Gather branch information**. These commands do not need `$BASE` and can run in parallel:
   - `git status`: check for uncommitted changes
   - `git branch --show-current`: get current branch name. This is the **PR branch**: every push below must still be on it (step 10)
   - `git diff --stat`: summary of uncommitted changes
   - `gh pr list --head $(git branch --show-current) --json number,url,state`: check if PR already exists

   The two commands below need `$BASE`, re-assigned as in step 1:
   ```bash
   BASE=$(gh pr view --json baseRefName --jq .baseRefName 2>&1) || { case "$BASE" in *"no pull requests found"*) BASE=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name) ;; *) echo "Unable to resolve the base branch: $BASE" >&2; exit 1 ;; esac; }
   [ -n "$BASE" ] || { echo "Unable to resolve the base branch" >&2; exit 1; }
   git log "origin/$BASE"..HEAD --oneline
   git diff "origin/$BASE"...HEAD --stat
   ```

3. **Handle existing PR, then rebase only when it is safe**:
   If a PR already exists, **ASK THE USER** which workflow they want (when running headless, with no user to ask, use Option B: it never rewrites history the remote already has):
   - **Option A: AI feedback workflow**: recreate all commits (step 5). Rebasing is safe: step 10 force-pushes this option.
   - **Option B: Incremental workflow**: add commits on top of the remote history. Do NOT rebase: step 10's plain `git push` fails as non-fast-forward if commit IDs the remote has were rewritten.

   For a new PR (no existing PR yet) or Option A, rebase now, before adding any commits:
   - **Never use `git stash`**: the stash stack is shared by every worktree and session of this repository, so a pop can restore someone else's changes. If `git status --porcelain` prints anything, review it first (nothing that must not be committed, such as secrets or scratch files), then set the work aside as a WIP commit; step 5 turns it into real commits:
     ```bash
     git add -A && git commit -m "chore: WIP snapshot before rebase" \
       || { echo "WIP commit failed (hook, signing or staging error): STOP, nothing was reset" >&2; exit 1; }
     [ -z "$(git status --porcelain)" ] || { echo "Uncommitted changes remain after the WIP commit: STOP before rebasing" >&2; exit 1; }
     ```
   - **Rebase**:
     ```bash
     BASE=$(gh pr view --json baseRefName --jq .baseRefName 2>&1) || { case "$BASE" in *"no pull requests found"*) BASE=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name) ;; *) echo "Unable to resolve the base branch: $BASE" >&2; exit 1 ;; esac; }
     [ -n "$BASE" ] || { echo "Unable to resolve the base branch" >&2; exit 1; }
     git rebase "origin/$BASE"
     ```
   - **Handle rebase conflicts** (if any): read each conflicted file, resolve the markers, `git add <file>`, then `git rebase --continue`. If a conflict cannot be resolved with confidence, run `git rebase --abort`, then undo the WIP commit if one was made (`git log -1 --format=%s` prints `chore: WIP snapshot before rebase`: run `git reset --soft HEAD~1`), report the conflicting files to the user, and stop.

4. **Handle the base branch** (if the current branch is the base branch itself):
   - Create a new feature branch from changes
   - Generate a descriptive branch name (e.g., `fix/lint-errors`, `feat/add-caching`)
   - Continue PR process on the new branch, which is now the PR branch

5. **Recreate history (Option A) and handle uncommitted changes**. For Option A, the first bullet and the verification after the commit format below always run, even when nothing is uncommitted. The remaining bullets apply whenever uncommitted changes exist, including a WIP commit from step 3:
   - **Option A only**: recreate every commit. Back up the branch, then soft-reset to the fork point (this also uncommits a WIP snapshot). Never reset to `origin/$BASE` by name: a later fetch can move it, and recommitting this tree on the newer base silently reverts everything the base gained. Note the printed backup name: the verification re-assigns `BACKUP` to it, and step 10 deletes it after a successful push.
     ```bash
     [ -z "$(git status --porcelain)" ] || { echo "Uncommitted changes remain: STOP before creating the backup" >&2; exit 1; }
     BASE=$(gh pr view --json baseRefName --jq .baseRefName 2>&1) || { case "$BASE" in *"no pull requests found"*) BASE=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name) ;; *) echo "Unable to resolve the base branch: $BASE" >&2; exit 1 ;; esac; }
     [ -n "$BASE" ] || { echo "Unable to resolve the base branch" >&2; exit 1; }
     FORK_POINT=$(git merge-base HEAD "origin/$BASE") || { echo "Cannot resolve the fork point: STOP before resetting" >&2; exit 1; }
     BACKUP="backup/pr-$(date +%s)-$$-$RANDOM"
     git branch "$BACKUP" || { echo "Failed to create backup branch $BACKUP: STOP before resetting" >&2; exit 1; }
     echo "Backup branch: $BACKUP"
     git reset --soft "$FORK_POINT" && git reset HEAD .
     ```
   - Otherwise (a new PR), if step 3 created a WIP commit, confirm `git log -1 --format=%s` prints `chore: WIP snapshot before rebase`, then undo it with `git reset --soft HEAD~1` so its contents are uncommitted again
   - Analyze and group related changes logically
   - **Create small, atomic commits with detailed explanations**:
     * Each commit = ONE logical change
     * Use conventional commit format: `type(scope): subject`
     * Write multi-line commit messages explaining WHAT, WHY, and HOW

   **Commit message format**:
   ```
   type(scope): short description (max 50 chars)

   Detailed explanation of what this commit does and why.
   Include before/after behavior if applicable.
   ```

   **Option A only: verify the recreated history.** Both commands below must print nothing: the recreated branch must have exactly the tree it had before.
   ```bash
   BACKUP=<backup branch printed in step 5>
   git status --porcelain
   git diff "$BACKUP"
   ```
   Then confirm the recreated history kept what the base gained, which the checks above cannot see (a reset onto a moved `origin/$BASE` leaves the tree identical while the branch's diff reverts the base's gains). The block must end by printing `File-set check passed`.
   ```bash
   BASE=$(gh pr view --json baseRefName --jq .baseRefName 2>&1) || { case "$BASE" in *"no pull requests found"*) BASE=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name) ;; *) echo "Unable to resolve the base branch: $BASE" >&2; exit 1 ;; esac; }
   [ -n "$BASE" ] || { echo "Unable to resolve the base branch" >&2; exit 1; }
   BACKUP=<backup branch printed in step 5>
   OLD_FORK=$(git merge-base "$BACKUP" "origin/$BASE") || { echo "Cannot resolve the backup's fork point: STOP" >&2; exit 1; }
   NEW_FORK=$(git merge-base HEAD "origin/$BASE") || { echo "Cannot resolve HEAD's fork point: STOP" >&2; exit 1; }
   BEFORE=$(git diff --name-only "$OLD_FORK" "$BACKUP") || { echo "git diff failed: STOP" >&2; exit 1; }
   AFTER=$(git diff --name-only "$NEW_FORK" HEAD) || { echo "git diff failed: STOP" >&2; exit 1; }
   BASE_CHANGED=$(git diff --name-only "$OLD_FORK" "origin/$BASE") || { echo "git diff failed: STOP" >&2; exit 1; }
   # A file the squash newly brought into the branch's diff that the base changed since the fork is a reverted base change.
   REVERTED=$(comm -12 <(comm -13 <(sort <<<"$BEFORE") <(sort <<<"$AFTER")) <(sort <<<"$BASE_CHANGED"))
   if [ -n "$REVERTED" ]; then printf 'Squash reverted base changes in:\n%s\nSTOP\n' "$REVERTED" >&2; exit 1; fi
   echo "File-set check passed"
   ```

   **If any check fails**, first preserve anything uncommitted (edits made during commit recreation are in no commit, so the reset below would discard them): commit them to a rescue branch, reset, then redo Option A from the top of this step:
   ```bash
   BACKUP=<backup branch printed in step 5>
   if [ -n "$(git status --porcelain)" ]; then
     git add -A && git commit -m "chore: WIP rescue before re-reset" \
       || { echo "Rescue commit failed: STOP, do not reset over uninspected changes" >&2; exit 1; }
     RESCUE="rescue/squash-$(date +%s)-$$-$RANDOM"
     git branch "$RESCUE" || { echo "Failed to create rescue branch $RESCUE: STOP" >&2; exit 1; }
     echo "Rescue branch: $RESCUE"
   fi
   git reset --hard "$BACKUP"
   ```

6. **Analyze all changes** (existing + new commits):
   - Read the full diff: `git diff "origin/$BASE"...HEAD` (re-assign `BASE` as in step 1)
   - Identify the type of change (feature, bugfix, refactor, etc.)
   - Look for migration files, API spec changes, test coverage

7. **Generate PR content**:

   **Title**: Concise, descriptive title based on the changes.

   **Body**: Use the project's PR template if one exists (check `.github/PULL_REQUEST_TEMPLATE.md`). Otherwise use:

   ```markdown
   ## Summary
   3-5 bullets: WHAT changed and WHY, naming the files or areas each touches.

   ## Review guidance
   What should a reviewer focus on? Any trade-offs or shortcuts?

   ## Test plan
   The test files (and test names) that cover this change, and how they were run.
   ```

   Copy the `## Test Failure Evidence` section from the `develop` report when there is one.

   Do not include preamble or commentary before the first heading. Do not use emojis.

   **Link the issue in the PR body** based on the task source:

   Determine the task source (GitHub, Jira, or other) from the project's own config or conventions.

   **JIRA** (`type = "jira"`):
   - Do NOT use `Closes #N`, `Fixes #N`, or `Resolves #N` (those are GitHub Issue syntax)
   - Add a `## JIRA` section at the bottom of the body with a link to the ticket:
     `[PROJECT_KEY-NUMBER](https://your-jira-instance/browse/PROJECT_KEY-NUMBER)`
   - The PR title MUST start with `[PROJECT_KEY-NUMBER]` followed by a human-readable description (NOT the branch name)

   **GitHub** (default):
   - If `$ARGUMENTS` contains a GitHub Issue number (e.g., #42), add a `## Issue` section containing `Closes #42`. Whether the issue's acceptance criteria are all met is checked in review, not here.
   - Always place it under its own `## Issue` heading, not as trailing text inside another section, so a later review round can find and replace it without disturbing other sections.
   - Aim for one PR that finishes the issue. When you know that work stays open on it, write `Part of #42 (still open: <what>)` instead, so the merge does not close it.

   **Save the body to a file** so step 9 can check it and step 11 can submit it unchanged. Note the printed path: later shell blocks are fresh shells and must re-assign `BODY_FILE` to it.
   ```bash
   BODY_FILE=$(mktemp)
   cat > "$BODY_FILE" <<'EOF'
   [THE BODY]
   EOF
   echo "PR body saved to $BODY_FILE"
   ```

8. **Run preflight CI checks locally** before pushing:
   Run the full checks:
   ```bash
   the project's CI-equivalent check command (see its Makefile, package.json scripts, or CI config)
   ```
   It is only as complete as the project configured it: if it is not the same target CI runs, also run the CI steps it omits (read the CI workflow file to list them). This must pass before any push. Fix any failures before proceeding.

   If the project has pre-push invariant scripts (`invariants/*.sh`), run every one against the base (`for s in invariants/*.sh; do bash "$s" . "$BASE" || echo "FAIL: $s"; done`, with `BASE` resolved as in step 1) and fix every failure: the pre-push hook runs the same scripts, and a push it blocks is fixed by correcting the reported problem, never by `--no-verify`.

   If the project has an executable `.claude/scripts/prepush-check.sh` (project-specific mechanical checks), run it too: every `FAIL` line blocks, every `WARN` line needs confirming before pushing.

9. **Verify authorship and text** before pushing. `ISSUE` is the issue number from `$ARGUMENTS`, digits only, or empty when there is none (step 7 then writes no closing link, so any closing reference in the body is stray):
   ```bash
   BODY_FILE=<path printed in step 7>
   ISSUE=<issue number from the arguments, digits only, or empty>
   BASE=$(gh pr view --json baseRefName --jq .baseRefName 2>&1) || { case "$BASE" in *"no pull requests found"*) BASE=$(gh repo view --json defaultBranchRef --jq .defaultBranchRef.name) ;; *) echo "Unable to resolve the base branch: $BASE" >&2; exit 1 ;; esac; }
   [ -n "$BASE" ] || { echo "Unable to resolve the base branch" >&2; exit 1; }
   prose() { awk '/^[[:space:]]*(```|~~~)/{f=!f; next} !f' | sed -E 's/``([^`]|`[^`])*``//g; s/`[^`]*`//g'; }
   ATTRIBUTION='^co-authored-by:|generated with claude|noreply@anthropic\.com|^claude <'
   git log "origin/$BASE"..HEAD --format='%an <%ae>%n%cn <%ce>%n%B' | grep -iE "$ATTRIBUTION"
   grep -iE "$ATTRIBUTION" "$BODY_FILE"
   git log "origin/$BASE"..HEAD --format='%ae%n%ce' | sort -u | grep -vxF "$(git config user.email)"
   git log "origin/$BASE"..HEAD --format='%s%n%b' | prose | grep -nF ' -- '
   prose < "$BODY_FILE" | grep -nF ' -- '
   prose < "$BODY_FILE" | grep -noiE \
     '\b(close[sd]?|fix(e[sd])?|resolve[sd]?)[[:space:]]*:?[[:space:]]+#[0-9]+' | grep -vE "#$ISSUE\$"
   ```
   It checks the branch's commits and the body file for AI attribution (co-author trailers, "generated with" lines, an AI author or committer), an author or committer other than `git config user.email`, a double dash used as punctuation (code spans and fenced blocks are exempt: use a colon, a comma or a single hyphen instead), and a closing keyword for any issue but `ISSUE` (a quoted `Closes #12` in prose closes #12 on merge: put it in a code span or say "stays open"). Every hit it reports is a hard stop: fix it (reword the commit, correct the author, or edit the body file) and re-run the check before pushing.

10. **Push the branch**. Every push in this command (this step, steps 14, 16 and 18) is this one block, guard and push in one call, since an editor switch would push the wrong branch. `PR_BRANCH` is the literal quoted name of the PR branch (step 4's new branch, else step 2's), never a command substitution (`$(git branch --show-current)` would make the guard always pass). `<flags>`: `-u` when the branch has no upstream yet, `--force-with-lease` whenever local history was rewritten (Option A, step 3's rebase, any amend, so every push in steps 14, 16 and 18), both together when both hold, neither for a plain push of new commits:
    ```bash
    PR_BRANCH='<literal PR branch from step 2 or 4>'  # never $(git ...)
    CUR=$(git branch --show-current)
    [ "$CUR" = "$PR_BRANCH" ] || { echo "On $CUR, not the PR branch $PR_BRANCH: push aborted" >&2; exit 1; }
    git push <flags> origin "$PR_BRANCH"
    ```
    For Option A, end only this step's push with `&& git branch -D <backup branch printed in step 5>`; if the push fails, keep the backup and report its name.

11. **Create or update PR**:
    ```bash
    BODY_FILE=<path printed in step 7>
    # New PR (--assignee @me ensures creator is always assigned)
    gh pr create --assignee @me --title "THE_TITLE" --body-file "$BODY_FILE" \
      || { echo "PR create failed: STOP" >&2; exit 1; }

    # Update existing PR
    gh pr edit <PR_NUMBER> --title "THE_TITLE" --body-file "$BODY_FILE" \
      || { echo "PR edit failed: STOP" >&2; exit 1; }

    # Once the PR is created or updated, remove the temporary body file
    rm -f "$BODY_FILE"

    # Move linked issues to in review (GitHub only); a worktree has no sova.db
    PRIMARY=$(cd "$(git rev-parse --git-common-dir)/.." && pwd)
    if [ "$(sova config get task_source.type --project "$PRIMARY")" = github ]; then
      REPO=$(sova config get github_repo --project "$PRIMARY")
      test -n "$REPO" || { echo "STOP: github_repo is unset" >&2; exit 1; }
      PR_NUM=$(gh pr view "$(git branch --show-current)" --repo "$REPO" --json number --jq .number) && sova linked-issues "$PR_NUM" --mark-in-review
    fi
    ```

12. **Trigger CodeRabbit review** (if configured): only once the code it should review is final. When steps 14-18 will run (they push again), defer this step until step 19, after the last push: a review of pre-fix code spends the bot's limited quota and goes stale.
    If the project uses an automated reviewer such as CodeRabbit and the PR was newly created (not an update), post a comment to trigger CodeRabbit. This is a fresh shell, so resolve the PR number again:
    ```bash
    PR_NUM=$(gh pr view --json number --jq .number) || { echo "Unable to resolve the PR number" >&2; exit 1; }
    gh pr comment "$PR_NUM" --body "@coderabbitai review"
    ```

13. **Return the PR URL** to the user.

### Post-Push: CI + Self-Review

These phases run after the PR is created/updated. They enable autonomous operation (push-to-ready-to-merge in one command).

14. **Visual verification** (if applicable):
    If the project has a `/verify-local` command AND changes affect UI (templates, CSS, JS, views, but not test-only or migration-only), follow the `/verify-local` procedure. Fix what it reveals, commit, and push with step 10's block before step 15, so CI and step 17 see the fix. Skip if no `/verify-local` command exists.

15. **Wait for CI pipeline**:
    ```bash
    PR_NUM=$(gh pr view --json number --jq .number) || { echo "Unable to resolve the PR number" >&2; exit 1; }
    PR_BASE=$(gh pr view "$PR_NUM" --json baseRefName --jq .baseRefName) \
      || { echo "Unable to resolve the PR base" >&2; exit 1; }
    # Required check names from the base branch's rulesets: when any exist, only they decide and each must register.
    REQ=$(gh api "repos/{owner}/{repo}/rules/branches/$PR_BASE" --jq '[.[] | select(.type == "required_status_checks")
      | .parameters.required_status_checks[]?.context] | unique' 2>/dev/null)
    case "$REQ" in "["*) ;; *) REQ="[]" ;; esac
    NO_CI=0
    for i in $(seq 1 16); do
      # Resolved every poll: a push during the wait moves the head, and the runs lookup and verdicts must name this one.
      SHA=$(gh pr view "$PR_NUM" --json headRefOid --jq .headRefOid) \
        || { echo "Unable to resolve the PR head" >&2; exit 1; }
      OUT=$(gh pr checks "$PR_NUM" --json name,bucket,link 2>&1)
      case "$OUT" in *"no checks reported"*) OUT="[]" ;; esac
      STATS=$(jq -r --argjson req "$REQ" 'if type != "array" then error("not a check list") else
        (if ($req | length) > 0 then map(select(.name as $n | $req | index($n))) else . end) as $d
        | [($d | length), ($d | map(select(.bucket == "pending")) | length),
           ($d | map(select(.bucket == "cancel")) | length),
           ($d | map(select(.bucket != "pass" and .bucket != "skipping" and .bucket != "pending"
                             and .bucket != "cancel")) | length),
           (($req - map(.name)) | length), length] | @tsv end' <<<"$OUT" 2>/dev/null) \
        || { echo "Unable to read the PR's checks: $OUT" >&2; exit 1; }
      IFS=$'\t' read -r TOTAL PENDING CANCELED FAILED MISSING ALL <<<"$STATS"
      jq -r '.[] | "\(.bucket)\t\(.name)\t\(.link)"' <<<"$OUT"
      [ "$MISSING" -gt 0 ] && echo "missing: $MISSING required check(s) not registered"
      if [ "$TOTAL" -gt 0 ] && [ "$PENDING" -eq 0 ]; then
        if [ "$FAILED" -gt 0 ]; then echo "CI FAILED: $FAILED of $TOTAL did not pass"; exit 0
        elif [ "$CANCELED" -gt 0 ]; then echo "CI CANCELED: $CANCELED of $TOTAL canceled"; exit 0
        elif [ "$MISSING" -eq 0 ]; then echo "CI PASSED: all $TOTAL passed or were skipped (head $SHA)"; exit 0; fi
      fi
      # No check at all: five polls in a row with no workflow run either means CI never triggered for this head.
      if [ "$ALL" -eq 0 ]; then
        RUNS=$(gh api "repos/{owner}/{repo}/actions/runs?head_sha=$SHA&per_page=1" --jq .total_count 2>&1) \
          || { echo "Unable to list the workflow runs for head $SHA: $RUNS" >&2; exit 1; }
        case "$RUNS" in
          0) NO_CI=$((NO_CI + 1)) ;;
          ''|*[!0-9]*) echo "Unable to read the workflow run count: $RUNS" >&2; exit 1 ;;
          *) NO_CI=0 ;;
        esac
        if [ "$NO_CI" -ge 5 ]; then echo "NO CI TRIGGERED: no check and no workflow run for head $SHA"; exit 0; fi
      else NO_CI=0; fi
      [ "$i" -lt 16 ] && sleep 30
    done
    if [ "$ALL" -eq 0 ]; then echo "NO CHECKS: none reported on the PR head"
    else echo "CI PENDING: $PENDING of $TOTAL still pending"; fi
    ```
    It polls the PR head's checks every 30 seconds, at most 16 times (about 8 minutes). Every check must end as `pass` or `skipping`, and an empty check list is never a pass. A line starting `Unable to` is a failed lookup, never a CI result.

    **Run each wait as a synchronous foreground call** with a Bash `timeout` of 600000 ms, never as a background task: in headless mode nothing resumes you when a background task finishes, and ending a turn without a tool call ends the run. It ends with one verdict line; on `CI PENDING` or `NO CHECKS`, run it again as a new call, until another verdict or 30 minutes in total (a full test suite routinely runs longer than 15).

16. **Handle CI result** (the verdict line of the last step 15 call):
    - **`CI PASSED`**: every deciding check passed or was skipped (a path-filtered workflow is satisfied); continue to step 17.
    - **`CI FAILED`**: first read the evidence. Always read each job's step conclusions (`gh run view <run_id> --json jobs --jq '.jobs[] | [.databaseId, .name, .conclusion, ([.steps[]?.conclusion] | join(","))] | @tsv'`), since the stop decision below depends on them, and its annotations (`gh api repos/{owner}/{repo}/check-runs/<databaseId>/annotations`). A failing job with an empty steps list (it never started), or whose steps are all green but which hit a job-timeout envelope (`timed_out`, or an annotation naming the time limit), is a stop: run step 19, report every such job and the PR URL, and stop; do not fix-and-push, re-run, or continue to step 17. Otherwise read the failure logs (the project's `.claude/scripts/ci-failures.sh <PR>` hook when executable, else `gh run view <run_id> --log-failed` for each failing check whose `link` is a GitHub Actions run), analyze, fix, amend to the relevant commit, re-run step 9's check, push with step 10's block, and go back to step 15 (max 3 CI retry cycles total). If still failing after 3 attempts, stop and ask the user.
    - **`CI CANCELED`**: not a pass. Read the same evidence as `CI FAILED` before any re-run. A job that never started or hit the job-timeout envelope (`timed_out`, or `cancelled` with an annotation naming the time limit) is never re-run: run step 19, report every canceled job and stop. Otherwise trigger it again (re-push or `gh run rerun`) and go back to step 15; never continue to step 17 with a canceled check.
    - **`CI PENDING` once the 30 minutes are used up**: report the statuses and the PR URL, naming any required check listed as not registered, and suggest checking back later.
    - **`NO CI TRIGGERED`**: no check and no workflow run for the head commit, most likely because the workflows' path filters exclude every changed file. The step 8 local checks are the only verification: say exactly that in the report and in any CI comment, never "CI passed", then continue to step 17.
    - **`NO CHECKS` once the 30 minutes are used up**: a workflow run exists (or could not be listed) but no check registered. Report it and the PR URL; do not continue to step 17: an empty check list is never a pass.
    - **A line starting `Unable to`**: a `gh` or network failure, not a CI result. Run step 15 again; if it fails the same way twice, stop and report the error.

17. **Self-review the PR diff**:
    Review the actual diff that will be merged, as a senior engineer would:
    1. Fetch the PR number from the branch
    2. Fetch the diff, read every changed file, and analyse it deeply
    3. Post the review on GitHub
    4. If the review lists no finding, advisory ones included: skip step 18, go to step 19
    5. Otherwise: continue to step 18

18. **Address review findings**:
    Fix the findings:
    1. Score and address each finding (fix or acknowledge)
    2. Commit fixes
    3. Reply to review comments on GitHub
    4. Resolve threads
    5. Re-run step 9's checks, then push with step 10's block (`--force-with-lease`)
    6. Wait for CI again (go back to step 15 logic, max 3 total CI cycles across the entire run)

19. **Trigger CodeRabbit now** if step 12 was deferred, using step 12's block unchanged. Do the same before any early stop in step 16 (CI still pending, the retry limit reached, a failed or canceled job that is never re-run, or a job timeout), so a deferred trigger is never dropped.

20. **Report**:
    ```
    ## PR Summary

    Branch: <branch>
    PR: <url>
    CI: passed (attempt N)
    Review: approved / N findings addressed
    Status: ready to merge
    ```

## Cross-References

- **Before this**: Run `/review` to catch issues before pushing
- **Full workflow**: `/develop` -> `/review` -> `/pr`
- **After merge**: merge the PR, delete the branch, and capture anything learned
- **Need to reorganize commits first?** Reorganize the branch's commits into clean, logical units

## Rules

- If the branch has no commits ahead of the base branch and no uncommitted changes, inform the user
- All commits on the branch will be analyzed to generate the PR description
- NEVER merge the PR yourself unless the user explicitly asks
- Use `--force-with-lease` for force pushes, never `--force`
- NEVER skip CI checks or use `--no-verify`
- If CI fails 3 times, stop and ask the user for guidance
- Do NOT ask for or request reviewers: the user handles reviews themselves
- NEVER include AI references in commits or PRs
- NEVER use emojis in any output

## Arguments

- `issue_reference`

## Examples

```
/sova:pr
```
