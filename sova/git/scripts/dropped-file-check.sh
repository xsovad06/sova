#!/usr/bin/env bash
# /integrate-pr Update subroutine step 4b: did the rebase drop PR content? Run by
# `sova pr dropped-files <PR> <BASE>` from the PR worktree once the rebase completed (issues #1313, #1337).
# Compares the PR's per-file changed lines at refs/integrate-backup/<PR> with the rebased head, local git only.
# Prints DROPPED_FILE_CHECK_PASS, or names each DROPPED or SHRUNK file and exits 1.
BACKUP="refs/integrate-backup/${1:?usage: dropped-file-check.sh <PR_NUMBER> <BASE_BRANCH>}"
BASE="origin/${2:?usage: dropped-file-check.sh <PR_NUMBER> <BASE_BRANCH>}"
# Paths below are repo-relative: run from the top, so a shell left in a subdirectory still checks every file.
if ! cd "$(git rev-parse --show-toplevel)"; then
  echo "DROPPED_FILE_CHECK_ERROR: not inside the PR worktree: STOP." >&2
  exit 1
fi
if ! git rev-parse --verify --quiet "$BACKUP^{commit}" >/dev/null; then
  echo "DROPPED_FILE_CHECK_ERROR: $BACKUP is missing, but step 2 always creates it. The sequence was broken: STOP." >&2
  exit 1
fi
if [ -d "$(git rev-parse --git-path rebase-merge)" ] || [ -d "$(git rev-parse --git-path rebase-apply)" ]; then
  echo "DROPPED_FILE_CHECK_ERROR: the rebase is still in progress. Finish it first." >&2
  exit 1
fi
LIST=$(mktemp)
# --no-renames: a rename is a delete plus an add on both sides, independent of rename detection.
if ! git diff --numstat -z --no-renames "$BASE...$BACKUP" > "$LIST"; then
  echo "DROPPED_FILE_CHECK_ERROR: could not read the PR's file list from $BACKUP against $BASE: STOP." >&2
  rm -f "$LIST"
  exit 1
fi
LOST=0
# `git diff --quiet` exits 0 for no difference, 1 for a difference and anything else for a git error: an error is
# never read as "different", which would report DROPPED and tell the caller to reset.
git_error() {
  echo "DROPPED_FILE_CHECK_ERROR: a git read failed for $1 (exit $2): STOP." >&2
  rm -f "$LIST"
  exit 1
}
# One NUL-terminated "added<TAB>deleted<TAB>path" record per file; a path may hold tabs or newlines.
while IFS= read -r -d '' rec; do
  added=${rec%%$'\t'*}; rest=${rec#*$'\t'}; deleted=${rest%%$'\t'*}; file=${rest#*$'\t'}
  case "$added$deleted" in
    ''|*[!0-9-]*) echo "UNPARSEABLE: a numstat record from $BACKUP has no line counts" >&2; LOST=1; continue ;;
  esac
  # Nothing the PR wrote was lost when the rebased file is byte-identical to the backup's.
  rc=0; git --literal-pathspecs diff --quiet "$BACKUP" HEAD -- "$file" || rc=$?
  case "$rc" in 0) continue ;; 1) ;; *) git_error "$file" "$rc" ;; esac
  rc=0; now=$(git --literal-pathspecs diff --numstat --no-renames "$BASE...HEAD" -- "$file") || rc=$?
  [ "$rc" -eq 0 ] || git_error "$file" "$rc"
  if [ -z "$now" ]; then
    # Left the diff. That is legitimate only when the base already carries the PR's exact version of the file
    # (both sides deleted counts: both absent compares equal).
    rc=0; git --literal-pathspecs diff --quiet "$BASE" "$BACKUP" -- "$file" || rc=$?
    case "$rc" in
      0) ;;
      1)
        echo "DROPPED: $file is in the PR before the rebase, is absent after it, and the base's version differs" >&2
        LOST=1
        ;;
      *) git_error "$file" "$rc" ;;
    esac
  else
    read -r now_added now_deleted _ <<< "$now"
    # A binary side (numstat "-" before or after the rebase) has no line counts: presence only, above.
    if [ "$added" != "-" ] && [ "$now_added" != "-" ]; then
      before=$((added + deleted))
      after=$((now_added + now_deleted))
      # Sharp shrink: under half the changed lines, and at least 5 lines lost.
      if [ $((after * 2)) -lt "$before" ] && [ $((before - after)) -ge 5 ]; then
        echo "SHRUNK: $file had $before changed lines before the rebase and has $after after it" >&2
        LOST=1
      fi
    fi
  fi
done < "$LIST"
rm -f "$LIST"
if [ "$LOST" -ne 0 ]; then
  echo "DROPPED_FILE_CHECK_FAIL: the rebase lost PR content. Do not push: follow step 6 (reset to the backup ref) and hand off." >&2
  exit 1
fi
echo "DROPPED_FILE_CHECK_PASS"
