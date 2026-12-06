#!/usr/bin/env bash
# /integrate-pr Phase 6: the post-merge silent-revert audit, run by `sova pr revert-audit <PR>` (issue #1337).
# Moved unchanged from the command text: it judges what GitHub's merge record says landed, with the guard
# copy at origin/<base> and its negative control, and the last line is one verdict token (AUDIT_PASS,
# AUDIT_SKIPPED, AUDIT_UNRESOLVED, GUARD_NOT_LIVE or AUDIT_FAIL). Run from the primary checkout.
PR="${1:?usage: revert-audit.sh <PR_NUMBER>}"
GUARD_PATH="${SILENT_REVERT_GUARD:-invariants/silent-revert-guard.sh}"
BASE=$(gh pr view "$PR" --json baseRefName --jq .baseRefName)
GUARD=$(mktemp)
BASE_REF="refs/pr-base/$PR-$$"
trap 'rm -f "$GUARD"; git update-ref -d "$BASE_REF" 2>/dev/null' EXIT
# Also into an explicit ref, since a fetch mapping that skips the branch succeeds without creating origin/<base>.
git fetch origin "$BASE" "+refs/heads/$BASE:$BASE_REF" \
  || { echo "AUDIT_UNRESOLVED: fetch of origin/$BASE failed; verify by hand before cleanup"; exit 1; }
BASE_OID=$(git rev-parse --verify "$BASE_REF^{commit}") \
  || { echo "AUDIT_UNRESOLVED: cannot resolve origin/$BASE; verify by hand before cleanup"; exit 1; }
if ! git show "$BASE_OID:$GUARD_PATH" 2>/dev/null | grep -q SILENT_REVERT_RANGE; then
  echo "AUDIT_SKIPPED: no silent-revert guard honouring SILENT_REVERT_RANGE at origin/$BASE:$GUARD_PATH"
  exit 0
fi
MERGE_SHA=$(gh pr view "$PR" --json mergeCommit --jq '.mergeCommit.oid // empty')
COUNT=$(gh pr view "$PR" --json commits --jq '.commits | length')
if [ -z "$MERGE_SHA" ] || [ "${COUNT:-0}" -lt 1 ] || ! git cat-file -e "${MERGE_SHA}^{commit}" 2>/dev/null; then
  echo "AUDIT_UNRESOLVED: cannot resolve merge SHA/commit count; verify by hand before cleanup"
  exit 1
fi
PARENTS=$(( $(git rev-list --parents -n 1 "$MERGE_SHA" | wc -w) - 1 ))

if [ "$PARENTS" -ge 2 ]; then
  TITLE=$(gh pr view "$PR" --json title --jq .title)
  [ -n "$TITLE" ] || { echo "AUDIT_UNRESOLVED: cannot read the PR title; verify by hand before cleanup"; exit 1; }
  EXEMPT=$(git log --format=%B "${MERGE_SHA}^1..${MERGE_SHA}^2" | grep -i '^[[:space:]]*silent-revert-ok:')
  MESSAGE=(-m "$TITLE"); if [ -n "$EXEMPT" ]; then MESSAGE+=(-m "$EXEMPT"); fi
  MERGE_DATE=$(git log -1 --format=%cI "$MERGE_SHA")
  AUDIT_COMMIT=$(GIT_AUTHOR_NAME=integrate-pr GIT_AUTHOR_EMAIL=integrate-pr@localhost GIT_AUTHOR_DATE="$MERGE_DATE" \
    GIT_COMMITTER_NAME=integrate-pr GIT_COMMITTER_EMAIL=integrate-pr@localhost GIT_COMMITTER_DATE="$MERGE_DATE" \
    git commit-tree "${MERGE_SHA}^{tree}" -p "${MERGE_SHA}^1" "${MESSAGE[@]}") \
    || { echo "AUDIT_UNRESOLVED: cannot build the first-parent audit commit; verify by hand before cleanup"; exit 1; }
  RANGE="${MERGE_SHA}^1..${AUDIT_COMMIT}"; HOW="merge commit, judged as its first-parent diff"
elif [ "$COUNT" -eq 1 ]; then
  RANGE="${MERGE_SHA}~1..${MERGE_SHA}"; HOW="single-commit PR"
else
  # A squash of a long PR onto a short history has no ~COUNT ancestor: the wide range is then simply unavailable.
  WIDE=0; git rev-parse -q --verify "${MERGE_SHA}~${COUNT}" >/dev/null && WIDE=1
  if ! git rev-parse -q --verify "${MERGE_SHA}~1" >/dev/null; then
    echo "AUDIT_UNRESOLVED: ${MERGE_SHA} has no parent to judge against; verify by hand before cleanup"
    exit 1
  fi
  # Compare the first 60 characters of each subject only.
  # The lookup is its own statement: piped into `cut`, a failed `gh` would leave an empty list that selects the
  # squash range and audits only the last commit.
  if ! PR_HEADLINES=$(gh pr view "$PR" --json commits --jq '.commits[].messageHeadline'); then
    echo "AUDIT_UNRESOLVED: cannot read the PR's commit subjects; verify by hand before cleanup"
    exit 1
  fi
  PR_SUBJECTS=$(printf '%s\n' "$PR_HEADLINES" | cut -c1-60)
  LANDED=""; [ "$WIDE" -eq 1 ] && LANDED=$(git log --reverse --format=%s "${MERGE_SHA}~${COUNT}..${MERGE_SHA}" | cut -c1-60)
  PRIOR=$(git log --format=%s -n "$COUNT" "${MERGE_SHA}~1" | cut -c1-60)
  PR_COMMIT_ON_BASE=0
  while IFS= read -r SUBJECT; do
    [ -n "$SUBJECT" ] && printf '%s\n' "$PRIOR" | grep -qFx -- "$SUBJECT" && PR_COMMIT_ON_BASE=1
  done <<< "$PR_SUBJECTS"
  case "$(git log -1 --format=%s "$MERGE_SHA")" in *"(#$PR)") PR_SUFFIX=1 ;; *) PR_SUFFIX=0 ;; esac
  if [ "$WIDE" -eq 1 ] && [ "$PR_SUBJECTS" = "$LANDED" ]; then
    RANGE="${MERGE_SHA}~${COUNT}..${MERGE_SHA}"; HOW="rebase merge"
  elif [ "$PR_SUFFIX" -eq 1 ] && [ "$PR_COMMIT_ON_BASE" -eq 0 ]; then
    RANGE="${MERGE_SHA}~1..${MERGE_SHA}"; HOW="squash merge"
  elif [ "$WIDE" -eq 0 ]; then
    echo "AUDIT_UNRESOLVED: ${MERGE_SHA}~${COUNT} does not exist and the landing is not a squash; verify by hand before cleanup"
    exit 1
  else
    RANGE="${MERGE_SHA}~${COUNT}..${MERGE_SHA}"; HOW="unclassified landing, widest window"
    echo "NOTE: cannot tell how PR #$PR's $COUNT commit(s) landed; auditing the whole $COUNT-commit window, which may include other PRs' commits. Judge any flag on a commit that is not this PR's on its own merits."
  fi
fi
echo "Auditing $RANGE ($HOW, $(git rev-list --count "$RANGE") commit(s))"

git show "$BASE_OID:$GUARD_PATH" > "$GUARD"
if SILENT_REVERT_RANGE="0000000000000000000000000000000000000000..HEAD" bash "$GUARD" . "$BASE" >/dev/null 2>&1; then
  echo "GUARD_NOT_LIVE: the guard exited 0 on an unresolvable range"
  exit 3
fi
if SILENT_REVERT_RANGE="$RANGE" bash "$GUARD" . "$BASE"; then echo "AUDIT_PASS"; else echo "AUDIT_FAIL"; exit 4; fi
