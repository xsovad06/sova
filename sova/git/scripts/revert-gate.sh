#!/usr/bin/env bash
# /integrate-pr Phase 2b: the silent-revert trial merge gate, run by `sova pr revert-gate <PR>` (issue #1337).
# Moved unchanged from the command text: the guard is the copy at origin/<base>, never the PR's, a negative
# control proves it live, and the last line is one verdict token (GATE_PASS <sha>, GATE_SKIPPED, GATE_CONFLICT,
# GATE_REPLAY_CONFLICT, GUARD_NOT_LIVE, GATE_FAIL or GATE_ERROR). SILENT_REVERT_GUARD overrides the guard path.
  PR="${1:?usage: revert-gate.sh <PR_NUMBER>}"
  GUARD_PATH="${SILENT_REVERT_GUARD:-invariants/silent-revert-guard.sh}"
  COMMON_DIR=$(git rev-parse --git-common-dir 2>/dev/null)
  case "$COMMON_DIR" in /*) PRIMARY_ROOT="${COMMON_DIR%/.git}" ;; *) PRIMARY_ROOT="$(git rev-parse --show-toplevel)" ;; esac
  cd "$PRIMARY_ROOT" || exit 1
  BASE=$(gh pr view "$PR" --json baseRefName --jq .baseRefName)
  [ -n "$BASE" ] || { echo "GATE_ERROR: cannot resolve the base branch"; exit 1; }
  # Per invocation, so a second gate run for the same PR cannot move the refs this run judges.
  TRIAL_REF="refs/pr-trial/$PR-$$"
  BASE_REF="refs/pr-base/$PR-$$"
  GUARD=$(mktemp)
  TRIAL=$(mktemp -d)
  trap 'git -C "$TRIAL" rebase --abort 2>/dev/null; git worktree remove --force "$TRIAL" 2>/dev/null;
        rm -rf "$TRIAL" "$GUARD"; git update-ref -d "$TRIAL_REF" 2>/dev/null; git update-ref -d "$BASE_REF" 2>/dev/null
        git worktree prune' EXIT
  # Also into an explicit ref, since a fetch mapping that skips the branch succeeds without creating origin/<base>.
  git fetch origin "$BASE" "+refs/heads/$BASE:$BASE_REF" || { echo "GATE_ERROR: fetch of origin/$BASE failed"; exit 1; }
  BASE_OID=$(git rev-parse --verify "$BASE_REF^{commit}") || { echo "GATE_ERROR: cannot resolve origin/$BASE"; exit 1; }
  if ! git show "$BASE_OID:$GUARD_PATH" 2>/dev/null | grep -q SILENT_REVERT_RANGE; then
    echo "GATE_SKIPPED: no silent-revert guard honouring SILENT_REVERT_RANGE at origin/$BASE:$GUARD_PATH"
    exit 0
  fi
  git show "$BASE_OID:$GUARD_PATH" > "$GUARD"

  # The PR ref works for same-repo and fork PRs alike; a fork's branch is not in origin.
  git fetch origin "+refs/pull/$PR/head:$TRIAL_REF" || { echo "GATE_ERROR: cannot fetch the PR head"; exit 1; }
  HEAD_OID=$(gh pr view "$PR" --json headRefOid --jq .headRefOid)
  if [ "$(git rev-parse "$TRIAL_REF")" != "$HEAD_OID" ]; then
    echo "GATE_ERROR: fetched PR head is not headRefOid $HEAD_OID yet (a push just landed); retry shortly"
    exit 1
  fi

  # Reproduce what Phase 5 will land. Only a certain rebase merge of a linear PR
  # is replayed commit by commit; everything else is judged as one merged result.
  # `sova pr revert-gate` passes the method it loaded; a failed lookup stops the gate rather than becoming `auto`.
  METHOD="${SOVA_MERGE_METHOD:-}"
  if [ -z "$METHOD" ]; then
    METHOD=$(python3 -c "from pathlib import Path; from sova.config.loader import load_config; \
print(load_config(Path('.')).integration.merge_method)" 2>/dev/null)
  fi
  [ -n "$METHOD" ] || { echo "GATE_ERROR: cannot resolve integration.merge_method"; exit 1; }
  if [ "$METHOD" = auto ]; then
    ALLOWED=$(gh repo view --json rebaseMergeAllowed,squashMergeAllowed,mergeCommitAllowed \
      --jq '"\(.rebaseMergeAllowed) \(.squashMergeAllowed) \(.mergeCommitAllowed)"' 2>/dev/null)
    [ "$ALLOWED" = "true false false" ] && METHOD=rebase
  fi
  REPLAY=merged
  if [ "$METHOD" = rebase ] && [ -z "$(git rev-list --merges "$BASE_OID..$TRIAL_REF")" ]; then
    REPLAY=rebase
  fi
  GIT_VER=$(git version | sed -E 's/^git version ([0-9]+)\.([0-9]+).*/\1 \2/')
  GIT_MAJOR=${GIT_VER% *}; GIT_MINOR=${GIT_VER#* }
  if [ "$REPLAY" = merged ] && { [ "$GIT_MAJOR" -lt 2 ] || { [ "$GIT_MAJOR" -eq 2 ] && [ "$GIT_MINOR" -lt 38 ]; }; }; then
    echo "NOTE: git $GIT_MAJOR.$GIT_MINOR has no merge-tree --write-tree (needs 2.38+); falling back to the rebase replay, which can conflict where the real $METHOD merge would not"
    REPLAY=rebase-fallback
  fi
  echo "Merge method: $METHOD; replay: $REPLAY"

  if [ "$REPLAY" = merged ]; then
    MERGE_OUT=$(git merge-tree --write-tree "$BASE_OID" "$TRIAL_REF")
    RC=$?
    if [ "$RC" -eq 1 ]; then
      echo "GATE_CONFLICT: merging the PR head into origin/$BASE conflicts"
      exit 2
    fi
    [ "$RC" -eq 0 ] || { echo "GATE_ERROR: git merge-tree failed with exit $RC"; exit 1; }
    TITLE=$(gh pr view "$PR" --json title --jq .title)
    [ -n "$TITLE" ] || { echo "GATE_ERROR: cannot read the PR title"; exit 1; }
    EXEMPT=$(git log --format=%B "$BASE_OID..$TRIAL_REF" | grep -i '^[[:space:]]*silent-revert-ok:')
    MESSAGE=(-m "$TITLE"); if [ -n "$EXEMPT" ]; then MESSAGE+=(-m "$EXEMPT"); fi
    TRIAL_COMMIT=$(GIT_AUTHOR_NAME=integrate-pr GIT_AUTHOR_EMAIL=integrate-pr@localhost \
      GIT_COMMITTER_NAME=integrate-pr GIT_COMMITTER_EMAIL=integrate-pr@localhost \
      git commit-tree "$(printf '%s\n' "$MERGE_OUT" | head -1)" -p "$BASE_OID" "${MESSAGE[@]}") \
      || { echo "GATE_ERROR: cannot build the trial merge commit"; exit 1; }
    DIR="$PRIMARY_ROOT"
    RANGE="$BASE_OID..$TRIAL_COMMIT"
  else
    git worktree add --detach "$TRIAL" "$TRIAL_REF" >/dev/null || { echo "GATE_ERROR: cannot create the trial worktree"; exit 1; }
    if ! git -C "$TRIAL" rebase "$BASE_OID" >/dev/null 2>&1; then
      echo "GATE_REPLAY_CONFLICT: replaying the PR's commits one by one onto origin/$BASE conflicts"
      exit 2
    fi
    DIR="$TRIAL"
    RANGE="$BASE_OID..HEAD"
  fi

  # Negative control: a guard that passes an unresolvable range is not live.
  if SILENT_REVERT_RANGE="0000000000000000000000000000000000000000..HEAD" \
      bash "$GUARD" "$DIR" "$BASE" >/dev/null 2>&1; then
    echo "GUARD_NOT_LIVE: the guard exited 0 on an unresolvable range"
    exit 3
  fi

  if SILENT_REVERT_RANGE="$RANGE" bash "$GUARD" "$DIR" "$BASE"; then
    echo "GATE_PASS $HEAD_OID"
  else
    echo "GATE_FAIL"
    exit 4
  fi
