#!/usr/bin/env bash
# /integrate-pr Phase 2b: the silent-revert trial merge gate, run by `sova pr revert-gate <PR>` (issue #1337).
# Moved unchanged from the command text: the guard is the copy at origin/<base>, never the PR's, a negative
# control proves it live, and the last line is one verdict token (GATE_PASS <sha>, GATE_SKIPPED, GATE_CONFLICT,
# GATE_REPLAY_CONFLICT, GUARD_NOT_LIVE, GATE_FAIL, GATE_TITLE_SCOPE or GATE_ERROR). SILENT_REVERT_GUARD overrides the
# guard path; SOVA_TITLE_SCOPES lists the configured scopes, narrowest first, a GATE_TITLE_SCOPE may suggest (unset:
# core; empty: none).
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
  # `sova pr revert-gate` passes the method `sova pr merge` will use, with `auto` already resolved (`queue` when the
  # merge enqueues); a failed lookup stops the gate rather than becoming `auto`, and an unresolved `auto` is never
  # guessed here.
  # SOVA_MERGE_METHOD_ERROR is why `sova pr revert-gate` could not resolve the method; it ends the gate only here,
  # after the guard check, so a base without the guard still skips.
  if [ -n "${SOVA_MERGE_METHOD_ERROR:-}" ]; then
    echo "GATE_ERROR: $SOVA_MERGE_METHOD_ERROR"
    exit 1
  fi
  METHOD="${SOVA_MERGE_METHOD:-}"
  if [ -z "$METHOD" ]; then
    METHOD=$(python3 -c "from pathlib import Path; from sova.config.loader import load_config; \
print(load_config(Path('.')).integration.merge_method)" 2>/dev/null)
  fi
  [ -n "$METHOD" ] || { echo "GATE_ERROR: cannot resolve integration.merge_method"; exit 1; }
  if [ "$METHOD" = auto ]; then
    echo "GATE_ERROR: integration.merge_method is auto, which only \`sova pr revert-gate\` resolves; run the gate through it"
    exit 1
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
    TREE=$(printf '%s\n' "$MERGE_OUT" | head -1)
    # The merged result as one commit on the base tip, titled $1 and carrying the PR's silent-revert-ok: lines.
    trial_commit() {
      local message=(-m "$1")
      if [ -n "$EXEMPT" ]; then message+=(-m "$EXEMPT"); fi
      GIT_AUTHOR_NAME=integrate-pr GIT_AUTHOR_EMAIL=integrate-pr@localhost \
        GIT_COMMITTER_NAME=integrate-pr GIT_COMMITTER_EMAIL=integrate-pr@localhost \
        git commit-tree "$TREE" -p "$BASE_OID" "${message[@]}"
    }
    TRIAL_COMMIT=$(trial_commit "$TITLE") || { echo "GATE_ERROR: cannot build the trial merge commit"; exit 1; }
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

  if GUARD_OUT=$(SILENT_REVERT_RANGE="$RANGE" bash "$GUARD" "$DIR" "$BASE"); then
    [ -z "$GUARD_OUT" ] || printf '%s\n' "$GUARD_OUT"
    echo "GATE_PASS $HEAD_OID"
    exit 0
  fi
  printf '%s\n' "$GUARD_OUT"

  # Issue #1650: the merged result is judged as one commit titled with the PR title, so a PR whose own commits each
  # pass can fail only because the title's scope does not cover what the PR deletes. That is GATE_TITLE_SCOPE, never
  # a pass: only when the PR's own commits pass, every finding is an out-of-scope line count (no undone recent work,
  # no protected-file deletion, no weak exemption), and the guard passes the same result under the suggested title.
  [ "$REPLAY" = merged ] || { echo "GATE_FAIL"; exit 4; }
  # Any guard line that is a finding in another shape (a protected-file or check (2) line, one the guard adds later)
  # counts as unflagged, so it keeps the verdict GATE_FAIL instead of being dropped by a pattern.
  FINDINGS=$(printf '%s\n' "$GUARD_OUT" | grep -E '^[[:space:]]+[0-9a-f]{8} ')
  FLAGGED=$(printf '%s\n' "$FINDINGS" | sed -n -E 's/^  [0-9a-f]{8} deleted [0-9]+ lines from (.*) \(scope: [^)]*\)$/\1/p')
  if [ -z "$FLAGGED" ] || [ "$(printf '%s\n' "$FINDINGS" | wc -l)" -ne "$(printf '%s\n' "$FLAGGED" | wc -l)" ]; then
    echo "GATE_FAIL"
    exit 4
  fi
  if ! OWN_OUT=$(SILENT_REVERT_RANGE="$BASE_OID..$TRIAL_REF" bash "$GUARD" "$PRIMARY_ROOT" "$BASE" 2>&1); then
    echo "The PR's own commits fail the guard too:"
    printf '%s\n' "$OWN_OUT"
    echo "GATE_FAIL"
    exit 4
  fi
  if ! [[ "$TITLE" =~ ^([a-z][a-z0-9]*)(\([^\)]*\))?(!)?:[[:space:]]*(.+)$ ]]; then
    echo "The PR title is not a type(scope): subject line, so no scope can be suggested."
    echo "GATE_FAIL"
    exit 4
  fi
  if [ -n "${BASH_REMATCH[3]}" ]; then
    echo "The PR title carries a breaking-change marker (!), which the commit-format check does not accept, so no scope can be suggested."
    echo "GATE_FAIL"
    exit 4
  fi
  TITLE_TYPE="${BASH_REMATCH[1]}"
  TITLE_SUBJECT="${BASH_REMATCH[4]}"
  # Character counts, as truncate_commit_line() measures: a C/POSIX locale would count bytes and cut mid-codepoint.
  UTF8_LOCALE=$(locale -a 2>/dev/null | grep -i -m1 -E '^(C\.UTF-?8|en_US\.UTF-?8)$') || UTF8_LOCALE=C
  # Sets FITTED to "type(scope): subject" within the 72-character commit-format limit, the subject cut at a word
  # boundary the way truncate_commit_line() (sova/core/steps/commit_convention.py) cuts it, so a wider scope never
  # yields a title the format check then rejects. Never call it through $(...): its locale change would then run in
  # a forked subshell, where Homebrew's bash sets the locale through libintl and CoreFoundation, which macOS does not
  # support after a fork without exec; under load the subshell crashed (SIGSEGV) and the gate fell to GATE_FAIL (#1680).
  fit_title() {
    local LC_ALL="$UTF8_LOCALE"
    export LC_ALL
    local head="$1: " subject="$2" room clipped
    if [ "$(( ${#head} + ${#subject} ))" -le 72 ]; then FITTED="$head$subject"; return 0; fi
    room=$(( 72 - ${#head} ))
    [ "$room" -ge 1 ] || return 1
    clipped="${subject:0:room}"
    clipped="${clipped%"${clipped##*[![:space:]]}"}"
    if [[ "${subject:room:1}" != [[:space:]] && "$clipped" == *" "* ]]; then
      clipped="${clipped% *}"
      clipped="${clipped%"${clipped##*[![:space:]]}"}"
    fi
    FITTED="$head${clipped:-${subject:0:room}}"
  }
  # The guard's own scope map, when it has one, rules out a scope before a full guard run is spent on it.
  eval "$(sed -n '/^scope_paths() {$/,/^}$/p' "$GUARD")"
  covers() {
    local paths prefix file owned
    declare -F scope_paths >/dev/null || return 0
    paths=$(scope_paths "$1")
    [ "$paths" = "*" ] && return 0
    while IFS= read -r file; do
      owned=false
      for prefix in $paths; do
        case "$file" in "$prefix"*) owned=true; break ;; esac
      done
      $owned || return 1
    done <<< "$FLAGGED"
  }
  # Unset means a direct run, where "core" is the one candidate; set but empty means no configured scope is in
  # the map, so nothing may be suggested (a scope the project does not configure would fail TITLE_INVALID).
  for SCOPE in ${SOVA_TITLE_SCOPES-core}; do
    covers "$SCOPE" || continue
    fit_title "$TITLE_TYPE($SCOPE)" "$TITLE_SUBJECT" || continue
    SUGGESTED=$FITTED
    [ "$SUGGESTED" != "$TITLE" ] || continue
    if ! SUGGESTED_COMMIT=$(trial_commit "$SUGGESTED"); then
      echo "GATE_ERROR: cannot build the suggested trial commit"
      exit 1
    fi
    if SILENT_REVERT_RANGE="$BASE_OID..$SUGGESTED_COMMIT" bash "$GUARD" "$DIR" "$BASE" >/dev/null 2>&1; then
      QUOTED=$(printf '%s' "$SUGGESTED" | sed "s/'/'\\\\''/g")
      echo "The PR's own commits pass the guard: only the title's scope does not cover what the merge deletes."
      echo "Suggested title (the guard passes the merged result under it): $SUGGESTED"
      echo "GATE_TITLE_SCOPE: $SCOPE; run: gh pr edit $PR --title '$QUOTED'"
      exit 5
    fi
  done
  echo "No configured scope covers what the merge deletes."
  echo "GATE_FAIL"
  exit 4
