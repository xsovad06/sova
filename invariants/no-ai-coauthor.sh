#!/usr/bin/env bash
# Invariant: No AI/Claude co-author references in commits
set -euo pipefail

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo "Usage: $0 <worktree-dir> [base-branch]"
  echo "Checks that no commit since origin/<base-branch> credits an AI co-author."
  exit 0
fi

WORKTREE_DIR="$1"
BASE_BRANCH="${2:-main}"

if ! git -C "$WORKTREE_DIR" rev-parse --verify --quiet "origin/$BASE_BRANCH^{commit}" >/dev/null; then
  echo "no-ai-coauthor: origin/$BASE_BRANCH cannot be resolved in $WORKTREE_DIR (fetch it first): failing rather than passing unchecked" >&2
  exit 1
fi
commits=$(git -C "$WORKTREE_DIR" log --format="%H %s%n%b" "origin/$BASE_BRANCH..HEAD")
[[ -z "$commits" ]] && exit 0

violations=$(echo "$commits" | grep -iE 'co-authored-by.*(claude|anthropic|copilot|openai|gemini|noreply@anthropic)|generated.*by.*claude' || true)

if [[ -n "$violations" ]]; then
  echo "FAIL: AI co-author references found in commits:"
  echo "$violations"
  exit 1
fi
exit 0
