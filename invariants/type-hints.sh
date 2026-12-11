#!/usr/bin/env bash
# Invariant: New Python functions must have type annotations
# Checks for def statements without -> return type annotation
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: $0 <worktree-dir> [base-branch]"
  echo "Checks that Python functions added against origin/<base-branch> declare a return type."
  exit 0
fi

WORKTREE_DIR="$1"
BASE_BRANCH="${2:-main}"

if ! git -C "$WORKTREE_DIR" rev-parse --verify --quiet "origin/$BASE_BRANCH^{commit}" >/dev/null; then
  echo "type-hints: origin/$BASE_BRANCH cannot be resolved in $WORKTREE_DIR (fetch it first): failing rather than passing unchecked" >&2
  exit 1
fi
changed_files=$(git -C "$WORKTREE_DIR" diff --name-only "origin/$BASE_BRANCH" -- '*.py')
[[ -z "$changed_files" ]] && exit 0

violations=""
while IFS= read -r f; do
  [[ -f "$WORKTREE_DIR/$f" ]] || continue
  # Skip test files and migrations
  [[ "$f" == tests/* || "$f" == */tests/* || "$f" == */migrations/* ]] && continue
  # Look for new function defs without return type annotation.
  # Multi-line signatures have -> on a later line, so extract function
  # names from the diff and check the actual file for the full signature.
  new_funcs=$(git -C "$WORKTREE_DIR" diff "origin/$BASE_BRANCH" -- "$f" \
    | grep '^+' | grep -v '^+++' \
    | grep -oE '^\+\s*def\s+\w+' \
    | sed 's/^+[[:space:]]*//' | sed 's/^def //' || true)
  [[ -z "$new_funcs" ]] && continue
  while IFS= read -r func_name; do
    # Extract the full signature from def to the line ending with ):  or -> ...:
    sig=$(awk "/def ${func_name}\\(/{found=1} found{print; count++; if(/^[^#]*):$/ || count>=20) exit}" "$WORKTREE_DIR/$f")
    if ! echo "$sig" | grep -q '\->'; then
      violations+="  $f: def ${func_name}()"$'\n'
    fi
  done <<< "$new_funcs"
done <<< "$changed_files"

if [[ -n "$violations" ]]; then
  echo "FAIL: New functions missing return type annotation (->):"
  echo "$violations"
  exit 1
fi
exit 0
