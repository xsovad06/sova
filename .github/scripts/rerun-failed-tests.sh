#!/usr/bin/env bash
# Run `make test-ci` and, when a few tests failed, re-run only those once.
# Run --help for the contract. A push to main only (#1738): nothing on a pull
# request may record a flake, so a pass on the second try would hide it there.
set -euo pipefail

readonly MAX_RERUN=5
readonly LAST_FAILED=".pytest_cache/v/cache/lastfailed"
# tests/conftest.py writes this when something went wrong outside any test, which a re-run would not see again.
readonly SESSION_PROBLEMS=".pytest_cache/v/sova/session_problems"

usage() {
  cat <<'EOT'
Usage: rerun-failed-tests.sh [VARIABLE=value ...]

Runs the command of `make test-ci`, passing any make overrides on. When it
fails on 1 to 5 tests and nothing else is wrong, runs those tests once more in
one process, with the project's warning filters unchanged.

Exits 0 when the first pass is green, or when every failed test passes the
second time. Each recovered test is then a flake: it gets a warning annotation,
a line in the job summary and a line in $RUNNER_TEMP/flaky-tests.txt, and
flaky=true is written to the step output.

Exits with the first pass's own status, and records no flake, when:
  - pytest did not finish the run (any exit status but 1)
  - no failed test, more than 5, or a file that could not be collected
  - the session reported a problem outside any test
  - line coverage of the first pass is under the --cov-fail-under floor
  - a re-run test fails again, is skipped, or is not found

Environment: RUNNER_TEMP, GITHUB_OUTPUT, GITHUB_STEP_SUMMARY (required)
EOT
}

# every_test_passed JUNIT_XML COUNT: true when exactly COUNT tests ran and all passed. pytest's exit status
# alone also accepts a skipped test, and a listed test the re-run never collected.
every_test_passed() {
  python3 - "$1" "$2" <<'PY'
import sys
import xml.etree.ElementTree as ET

suites = list(ET.parse(sys.argv[1]).getroot().iter("testsuite"))
total = {key: sum(int(suite.get(key, 0)) for suite in suites) for key in ("tests", "errors", "failures", "skipped")}
sys.exit(total != {"tests": int(sys.argv[2]), "errors": 0, "failures": 0, "skipped": 0})
PY
}

report_flakes() {
  local failed="$1" version test_id escaped
  version=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  cp "$failed" "$RUNNER_TEMP/flaky-tests.txt"
  echo "flaky=true" >> "$GITHUB_OUTPUT"
  printf '### Flaky tests (Python %s)\n\nFailed once, then passed on the re-run:\n\n' "$version" >> "$GITHUB_STEP_SUMMARY"
  while IFS= read -r test_id; do
    escaped="${test_id//'%'/%25}"
    echo "::warning title=Flaky test::${escaped} failed, then passed on the re-run (Python ${version})"
    echo "- \`$test_id\`" >> "$GITHUB_STEP_SUMMARY"
  done < "$failed"
}

main() {
  if [[ "${1:-}" == "--help" ]]; then
    usage
    exit 0
  fi
  : "${RUNNER_TEMP:?}" "${GITHUB_OUTPUT:?}" "${GITHUB_STEP_SUMMARY:?}"

  # make turns every failure into its own exit status 2. Running the command it would run keeps pytest's, which
  # tells failed tests (1) from a run that broke off.
  local recipe status=0
  recipe=$(make --no-print-directory -n test-ci "$@")
  rm -f "$SESSION_PROBLEMS"
  bash -ec "$recipe" || status=$?
  if [[ "$status" -eq 0 ]]; then
    exit 0
  fi

  give_up() {
    echo "No re-run verdict: $1" >&2
    exit "$status"
  }

  if [[ "$status" -ne 1 ]]; then
    give_up "pytest exited $status, so the run did not finish"
  fi
  if [[ -e "$SESSION_PROBLEMS" ]]; then
    give_up "the session reported a problem outside any test"
  fi
  if [[ ! -s "$LAST_FAILED" || "$(jq length "$LAST_FAILED")" == 0 ]]; then
    give_up "pytest's cache names no failed test"
  fi

  local failed="$RUNNER_TEMP/failed-tests.txt" count
  jq -r 'keys[]' "$LAST_FAILED" > "$failed" || give_up "pytest's cache is unreadable"
  count=$(wc -l < "$failed" | tr -d ' ')
  # A file that failed to import is listed by its path. The re-run would leave it out and pass.
  if grep -qv '::' "$failed"; then
    give_up "a test file could not be collected"
  fi
  if [[ "$count" -gt "$MAX_RERUN" ]]; then
    give_up "$count tests failed, more than $MAX_RERUN"
  fi

  # pytest-cov reports a missed floor with the same status as a failed test.
  local floor
  floor=$(sed -n 's/.*--cov-fail-under=\([0-9.]*\).*/\1/p' <<< "$recipe")
  if [[ -n "$floor" ]] && ! coverage report --precision=6 --fail-under="$floor" > /dev/null; then
    give_up "the first pass is under the coverage floor of $floor%"
  fi

  echo "Re-running $count failed test(s) once"
  local junit="$RUNNER_TEMP/rerun.xml"
  if ! pytest tests/ --lf --lfnf=none -q --timeout=60 --junitxml="$junit" \
      || ! every_test_passed "$junit" "$count"; then
    give_up "a failed test did not pass the re-run"
  fi
  report_flakes "$failed"
}

main "$@"
