#!/usr/bin/env bash
# Keep the `main is red` issue in step with main, and record flaky tests, after
# each CI run on a push to main. Run --help for the contract. Policy and
# history: docs/workflow-history.md, "Non-Strict Merge Policy".
#
# A lookup that fails must stop the script: a guess would open a second alert,
# or close one that still stands. Bash drops `set -e` inside $(...), so the
# functions called that way return a failure themselves.
set -euo pipefail

# red_main_issue() in sova/git/pr_phases.py finds the alert by this title and label.
readonly ALERT_TITLE="main is red: CI failed on a push to main"
readonly ALERT_LABEL="priority: critical"
readonly FLAKY_LABEL="flaky-test"
readonly FLAKY_ARTIFACT_PREFIX="flaky-tests-py"
readonly OCCURRENCE_PREFIX="<!-- flaky-occurrence: "
readonly OCCURRENCES_FOR_HIGH=3

usage() {
  cat <<'EOT'
Usage: main-red-alert.sh report
       main-red-alert.sh record

report  Any needed job failed or was cancelled: open the alert issue, or
        comment on the open one. Every needed job succeeded: close the open
        alert, but only when this commit is every one the alert recorded or a
        later one. Anything else leaves the issue as it is.
record  Comment on the open `flaky-test` issue of each test listed in this
        run's flaky-tests-py<version> artifacts, or open one. The third
        occurrence recorded in an issue raises it to `priority: high`.

Both exit non-zero when GitHub cannot be read or written, except that a commit
comparison that cannot be read leaves the alert open.

Environment:
  GH_TOKEN           token with issues: write and actions: read
  GH_REPO            owner/name
  GITHUB_SERVER_URL  e.g. https://github.com
  COMMIT_SHA         the pushed commit
  RUN_ID, RUN_URL    this workflow run
  NEEDS_JSON         toJSON(needs) (report only)
EOT
}

# The commit and run lines of every record. recorded_commits() reads the first one back.
record_lines() {
  printf '%s\n' "- Commit: $GITHUB_SERVER_URL/$GH_REPO/commit/$COMMIT_SHA" "- Run: $RUN_URL"
}

# List by label, not --search: the search index lags, so a just-created issue could be missed.
open_alert_number() {
  local open
  open=$(gh issue list --state open --label "$ALERT_LABEL" --limit 200 --json number,title) || return 1
  jq -r --arg t "$ALERT_TITLE" '[.[] | select(.title == $t)][0].number // empty' <<< "$open"
}

# The body and this job's own comments: anyone can comment, and their text is not a record.
readonly OWN_TEXTS='[.body, (.comments[] | select(.author.login == "github-actions") | .body)]'

# Every recorded commit, oldest record first. `- Commit:` lines only: a commit merely linked is not a failure.
recorded_commits() {
  gh issue view "$1" --json body,comments --jq \
    "$OWN_TEXTS"' | .[] | capture("(^|\n)- Commit: [^ \n]*/commit/(?<sha>[0-9a-f]{40})").sha'
}

raise_alert() {
  local failed body number prev state
  failed=$(jq -r 'to_entries[] | select(.value.result == "failure" or .value.result == "cancelled")
    | "- " + .key + " (" + .value.result + ")"' <<< "$NEEDS_JSON")
  body=$(printf 'CI failed on a push to main.\n\n%s\n\nFailed jobs:\n%s\n' "$(record_lines)" "$failed")
  number=$(open_alert_number)

  if [[ -z "$number" ]]; then
    # human-only: this is an alarm, not a task for the pipeline to triage or research.
    gh issue create --title "$ALERT_TITLE" --body "$body" \
      --label "type: bug" --label "$ALERT_LABEL" --label "agent:human-only"
    return
  fi

  prev=$(recorded_commits "$number" | tail -n 1)
  if [[ -n "$prev" && "$prev" != "$COMMIT_SHA" ]]; then
    body=$(printf '%s\n- Changes since the last alert: %s/%s/compare/%s...%s\n' \
      "$body" "$GITHUB_SERVER_URL" "$GH_REPO" "$prev" "$COMMIT_SHA")
  fi
  gh issue comment "$number" --body "$body"
  echo "Commented on issue #$number"
  # A maintainer may have closed it after the lookup, on the strength of an earlier green run: a comment on
  # a closed issue holds nothing, since `sova pr merge` reads open issues only, so this failure reopens it.
  state=$(gh issue view "$number" --json state --jq .state)
  if [[ "$state" != "OPEN" ]]; then
    gh issue reopen "$number"
    echo "Reopened issue #$number, closed while this failure was being recorded"
  fi
}

close_alert() {
  local number commits prev status relation
  number=$(open_alert_number)
  if [[ -z "$number" ]]; then
    echo "Main is green and no alert is open"
    return
  fi
  commits=$(recorded_commits "$number")
  if [[ -z "$commits" ]]; then
    echo "::warning::Left issue #$number open: it records no commit to compare this one with"
    return
  fi

  # Runs finish out of order, so the last record need not be the newest failure: this commit must cover them all.
  relation="a re-run of the same commit as the recorded failure"
  while IFS= read -r prev <&3; do
    status=$(gh api "repos/$GH_REPO/compare/$prev...$COMMIT_SHA" --jq .status) || status="unreadable"
    case "$status" in
      ahead) relation="a later commit than the recorded failures" ;;
      identical) ;;
      *)
        echo "::warning::Left issue #$number open: comparing $prev with $COMMIT_SHA gave '$status'"
        return
        ;;
    esac
  done 3<<< "$(sort -u <<< "$commits")"
  gh issue close "$number" --comment \
    "$(printf 'Main is green again: CI passed on %s.\n\n%s\n' "$relation" "$(record_lines)")"
}

report() {
  local verdict
  verdict=$(jq -r '[.[].result]
    | if any(. == "failure" or . == "cancelled") then "red"
      elif length > 0 and all(. == "success") then "green"
      else "unknown" end' <<< "$NEEDS_JSON")
  case "$verdict" in
    red) raise_alert ;;
    green) close_alert ;;
    *) echo "A needed job neither passed nor failed: leaving the alert as it is" ;;
  esac
}

open_flaky_issue() {
  local file="$1" entry="$2" body
  body=$(cat <<EOT
<!-- flaky-test-file: $file -->
## Objective
Find and fix what makes a test in \`$file\` fail now and then, so it stops costing CI re-runs.

## Detailed Description
CI on main recorded this flake. Each later occurrence in this file is added as a comment.

$entry

## Acceptance Criteria
- [ ] The cause is identified and named in the pull request, with how it was confirmed
- [ ] The test passes repeated runs in a setup that failed before the fix
- [ ] No warning filter, retry or skip is added to make it pass

## Files / Modules to Change
- [ ] \`$file\`, or the code it tests if the cause is there

## Dependencies
None
EOT
)
  gh issue create --title "Flaky test in $file" --body "$body" \
    --label "type: bug" --label "priority: medium" --label "$FLAKY_LABEL"
}

# raise_priority NUMBER ISSUE_JSON: set `priority: high`, unless the issue already has that or more.
raise_priority() {
  local number="$1" priorities label args=()
  priorities=$(jq -r '.labels[].name | select(startswith("priority: "))' <<< "$2")
  if grep -qxE 'priority: (high|critical|blocker)' <<< "$priorities"; then
    return
  fi
  while IFS= read -r label; do
    if [[ -n "$label" ]]; then args+=(--remove-label "$label"); fi
  done <<< "$priorities"
  gh issue edit "$number" --add-label "priority: high" "${args[@]+"${args[@]}"}"
}

record_flake() {
  local test_id="$1" version="$2" file marker digest occurrence entry issues issue number history known count
  file="${test_id%%::*}"
  marker="<!-- flaky-test-file: $file -->"
  # Names the run and not its attempt, so re-running this job adds nothing. Hashed: an id may hold `-->`.
  digest=$(printf '%s' "$test_id" | git hash-object --stdin)
  occurrence="${OCCURRENCE_PREFIX}run=$RUN_ID py=$version test=$digest -->"
  # shellcheck disable=SC2016 # literal backticks, for markdown
  entry=$(printf '`%s` failed, then passed on the re-run in the same job.\n\n- Python: %s\n%s\n\n%s\n' \
    "$test_id" "$version" "$(record_lines)" "$occurrence")

  issues=$(gh issue list --state open --label "$FLAKY_LABEL" --limit 200 --json number,body,labels)
  issue=$(jq -c --arg m "$marker" '[.[] | select(.body | contains($m))][0] // empty' <<< "$issues")
  if [[ -z "$issue" ]]; then
    open_flaky_issue "$file" "$entry"
    return
  fi

  number=$(jq -r .number <<< "$issue")
  history=$(gh issue view "$number" --json body,comments --jq "$OWN_TEXTS | tojson")
  known=$(jq --arg o "$occurrence" 'any(contains($o))' <<< "$history")
  count=$(jq --arg p "$OCCURRENCE_PREFIX" 'map(select(contains($p))) | length' <<< "$history")
  if [[ "$known" == "false" ]]; then
    gh issue comment "$number" --body "$entry"
    count=$((count + 1))
  fi
  if [[ "$count" -ge "$OCCURRENCES_FOR_HIGH" ]]; then
    raise_priority "$number" "$issue"
  fi
}

record() {
  local names name dir version test_id
  names=$(gh api --paginate "repos/$GH_REPO/actions/runs/$RUN_ID/artifacts?per_page=100" \
    --jq ".artifacts[].name | select(startswith(\"$FLAKY_ARTIFACT_PREFIX\"))" | sort -u)
  if [[ -z "$names" ]]; then
    echo "No flaky test to record"
    return
  fi
  dir=$(mktemp -d)
  # fd 3, so nothing in the loop can read the list from stdin.
  while IFS= read -r name <&3; do
    gh run download "$RUN_ID" --name "$name" --dir "$dir/$name"
    version="${name#"$FLAKY_ARTIFACT_PREFIX"}"
    while IFS= read -r test_id <&4; do
      record_flake "$test_id" "${version%-attempt*}"
    done 4< "$dir/$name/flaky-tests.txt"
  done 3<<< "$names"
}

main() {
  case "${1:-}" in
    --help) usage ;;
    report) report ;;
    record) record ;;
    *)
      usage >&2
      exit 2
      ;;
  esac
}

main "$@"
