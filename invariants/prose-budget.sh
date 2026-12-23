#!/usr/bin/env bash
# Invariant: added comment blocks and function docstrings in Python files stay short.
#
# Runs `sova checks prose` (sova/core/local_prose_rules.py, the same rules
# check_new_code gives the agent) on the lines added since the branch forked
# from origin/<base-branch>. Skipped when `validation.prose_budget` is false.
# Exempt a block or docstring with `# prose-budget: <reason>`.
set -euo pipefail

# Resolved before main() changes directory, which would point a relative BASH_SOURCE into the checked checkout.
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

usage() {
  echo "Usage: $0 <worktree-dir> [base-branch]"
  echo "Fails when lines added since origin/<base-branch> hold a Python comment block over"
  echo "validation.max_comment_block_lines or a function docstring over validation.max_docstring_lines"
  echo "that is also longer than its body. Exempt one with '# prose-budget: <reason>'."
}

# The shared git directory of a checkout, or nothing outside one. A hook's GIT_DIR would answer for any path.
git_common_dir() {
  (
    unset GIT_DIR GIT_COMMON_DIR GIT_WORK_TREE
    cd "$1" && common=$(git rev-parse --git-common-dir 2> /dev/null) && cd "$common" && pwd -P
  )
}

# Only a checkout or worktree of this script's own repository may supply the code that checks it.
runs_own_cli() {
  local script_repo registered top
  [[ -f "$worktree_dir/sova/core/local_prose_rules.py" ]] || return 1
  script_repo=$(git_common_dir "$script_dir") || return 1
  [[ "$(git_common_dir "$worktree_dir")" == "$script_repo" ]] || return 1
  # A hand-written .git file can name this repository's git directory, so only a registered worktree counts.
  top=$(cd "$worktree_dir" && pwd -P) || return 1
  registered=$(
    unset GIT_DIR GIT_COMMON_DIR GIT_WORK_TREE
    git -C "$script_dir" worktree list --porcelain
  ) || return 1
  grep -Fxq "worktree $top" <<< "$registered"
}

# SOVA's own checkout runs its own CLI: the installed one may predate the rules this branch changes.
sova_cli() {
  if runs_own_cli; then
    PYTHONPATH="$worktree_dir${PYTHONPATH:+:$PYTHONPATH}" python3 -m sova "$@"
  else
    sova "$@"
  fi
}

main() {
  if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    usage
    exit 0
  fi
  worktree_dir="$(cd "${1:-.}" && pwd)"
  local base_branch="${2:-main}"
  local enabled

  # `python3 -m` puts the current directory ahead of PYTHONPATH, so it must be the checked worktree.
  cd "$worktree_dir"
  # Without its dependencies `python3 -m sova` exits 1, which would read as findings.
  if runs_own_cli; then
    if ! PYTHONPATH="$worktree_dir${PYTHONPATH:+:$PYTHONPATH}" python3 -c 'import sova.cli.app'; then
      echo "FAIL: python3 cannot import the sova CLI's dependencies (activate the virtualenv or pip install -e .)."
      exit 2
    fi
  elif ! command -v sova > /dev/null 2>&1; then
    echo "FAIL: the sova CLI is not on PATH, so the prose budget cannot be checked (pip install -e .)."
    exit 2
  fi
  # A config that cannot be read leaves the check on: only an explicit false turns it off.
  enabled=$(sova_cli config get validation.prose_budget 2> /dev/null) || enabled=true
  case "$enabled" in
    false | False)
      echo "SKIP: validation.prose_budget is false."
      exit 0
      ;;
  esac
  sova_cli checks prose --base "origin/${base_branch}" --cwd "$worktree_dir"
}

main "$@"
