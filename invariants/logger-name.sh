#!/usr/bin/env bash
# Invariant: every module logger under sova/ is named `log`.
#
# The package logs through `log = get_logger(component="...")`. A module that
# names its logger `_log` or `logger` reads differently at every call site, and
# a test that patches `<module>.log` there patches nothing. Two modes share one
# rule. The default mode (CI's invariants job) checks lines a branch adds since
# it forked from origin/<base>; `--all` checks every tracked sova/*.py file
# (`make lint-tree`, run by `make lint`, the pre-push hook and CI), so an old
# name that no diff touches cannot survive either.
#
# Only column-0 assignments count, since a local variable or a parameter is not
# a module logger: a module-level `_log`, `logger` or `_logger` whatever it is
# assigned, and any other name assigned `get_logger(...)` or `getLogger(...)`.
# Known gap: a module logger assigned inside a module-level block (a `try:` or an
# `if`/`else` body) is indented, so it is not checked, and neither is a chained assignment such as
# `log = logger = get_logger(...)`, whose second name is not at the line start. No module does either today.
# An unresolvable base or a failed git call fails the check, never passes it.
#
# Escape hatch: end the line with `# logger-name: <reason>`.
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: $0 <worktree-dir> [base-branch]"
  echo "       $0 --all <worktree-dir>"
  echo "Checks that module-level loggers under sova/*.py are named 'log'."
  echo "Default mode checks lines added since the branch forked from origin/<base-branch>; --all checks every tracked file."
  echo "Exempt a line with '# logger-name: <reason>'."
  exit 0
fi

MODE=added
if [[ "${1:-}" == "--all" ]]; then
  MODE=all
  shift
fi
WORKTREE_DIR="${1:-.}"
BASE_BRANCH="${2:-main}"

# Candidates are "path:line:text"; each pattern is anchored at the start of the text.
PREFIX='^[^:]+:[0-9]+:'
OTHER_NAME='(_log|_?logger)[[:space:]]*(:[^=]*)?=([^=]|$)'
LOGGER_CALL='[A-Za-z_][A-Za-z0-9_]*[[:space:]]*(:[^=]*)?=[[:space:]]*([A-Za-z_][A-Za-z0-9_.]*\.)?(get_logger|getLogger)[[:space:]]*\('
NAMED_LOG='log[[:space:]]*(:[^=]*)?='
EXEMPTION='#[[:space:]]*logger-name:[[:space:]]*[^[:space:]]'

fail_git() {
  echo "FAIL: $1, so the module loggers cannot be checked."
  exit 1
}

# Print "path:line:text" for every line a unified diff (-U0) adds. A "+++ " line is a
# file header only between "diff --git" and the first "@@": inside a hunk it is an added
# line whose text starts with "++ ".
added_lines() {
  awk '
    /^diff --git / { header = 1; next }
    header && /^\+\+\+ / { path = substr($0, 7); next }
    /^@@/ { header = 0; match($0, /\+[0-9]+/); line = substr($0, RSTART + 1, RLENGTH - 1) + 0; next }
    header { next }
    /^\+/ { print path ":" line ":" substr($0, 2); line++ }
  '
}

main() {
  local candidates rc=0 fork diff violations
  if [[ "$MODE" == all ]]; then
    candidates=$(git -C "$WORKTREE_DIR" grep --no-color --no-column -n -E -e "^(${OTHER_NAME}|${LOGGER_CALL})" -- 'sova/*.py') || rc=$?
    # git grep exits 1 when nothing matches; anything above that is an error.
    if ((rc > 1)); then
      fail_git "git grep failed"
    fi
  else
    if ! git -C "$WORKTREE_DIR" rev-parse --verify --quiet "origin/${BASE_BRANCH}^{commit}" > /dev/null; then
      fail_git "cannot resolve origin/${BASE_BRANCH} (git fetch origin)"
    fi
    if ! fork=$(git -C "$WORKTREE_DIR" merge-base "origin/${BASE_BRANCH}" HEAD); then
      fail_git "git merge-base failed"
    fi
    # Explicit prefixes: added_lines() strips "+++ b/", whatever diff.noprefix or diff.mnemonicPrefix says.
    if ! diff=$(git -C "$WORKTREE_DIR" diff --no-color --no-ext-diff --src-prefix=a/ --dst-prefix=b/ -U0 "$fork" -- 'sova/*.py'); then
      fail_git "git diff failed"
    fi
    candidates=$(added_lines <<< "$diff")
  fi

  violations=$(grep -E "${PREFIX}(${OTHER_NAME}|${LOGGER_CALL})" <<< "$candidates" \
    | grep -vE "${PREFIX}${NAMED_LOG}" \
    | grep -vE "$EXEMPTION" || true)

  if [[ -n "$violations" ]]; then
    if [[ "$MODE" == all ]]; then
      echo "FAIL: module loggers under sova/ not named 'log':"
    else
      echo "FAIL: new module loggers under sova/ not named 'log':"
    fi
    sed -E 's/^([^:]+:[0-9]+):/  \1: /' <<< "$violations"
    echo ""
    echo "  log = get_logger(component=\"module.name\")"
    echo "If another name is genuinely required, end the line with '# logger-name: <reason>'."
    exit 1
  fi
  exit 0
}

main "$@"
