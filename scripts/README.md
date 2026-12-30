# SOVA Scripts

Utility scripts for project maintenance, diagnostics, and analysis.

## Testing

### `affected_tests.py`

Selects the test files a change touches, for `make check-fast` (#1695). Run it through the Makefile:

```bash
make check-fast                             # Linters, then only the selected test files
python3 scripts/affected_tests.py           # The selection alone: pytest targets on stdout, reasons on stderr
python3 scripts/affected_tests.py --backtest --since "30 days ago"   # How well the rules fit recent commits
```

It prints `tests/` when the whole suite must run and nothing when no test is involved. The selection rules, what they miss and the measured fit are in `docs/testing-guidelines.md`, "Fast Check".

### `redundant_tests.py`

Reports the tests that add no coverage of their own, from the per-test coverage `make test-redundancy` records (#1816). Run it through the Makefile, on demand and on an idle machine:

```bash
make test-redundancy                                      # Record the suite, then write build/test-redundancy/report.md
python3 scripts/redundant_tests.py build/test-redundancy  # Write it again, while the test files are unchanged
```

How to read the report, and what it cannot see, is in `docs/testing-guidelines.md`, "Redundancy Report".

## Failure Analysis

### `audit_sova_failures.py`

Comprehensive failure rate audit for the SOVA project.

**Purpose**: Diagnose failure patterns, track improvement over time, and identify systemic issues.

**Usage**:
```bash
# Human-readable report
python scripts/audit_sova_failures.py

# Detailed report with error messages
python scripts/audit_sova_failures.py --detailed

# JSON output for programmatic use
python scripts/audit_sova_failures.py --json
```

**Output**:
- Overall statistics (total runs, success/failure rates, cost)
- Timeout analysis (before/after fix comparison)
- Failure categorization (budget, gate checks, timeouts)
- Top failure-prone steps
- Error message clusters (with `--detailed`)

**When to Run**:
- After major infrastructure changes (LLM provider, timeout adjustments, pipeline refactors)
- Quarterly for trend tracking
- When investigating reported high failure rates

**Requirements**:
- Must be run from the SOVA project directory (works in main repo or worktrees)
- Requires read access to `.claude/sova.db`

**Example Output**:
```
OVERALL STATISTICS
Total Runs:       332
  Done:           207 (62.3%)
  Failed:         114 (34.3%)
  
TIMEOUT ANALYSIS
Before Fix: 319 runs, 112 failed (35.1%)
After Fix:  13 runs, 2 failed (15.4%)
  Improvement: 19.7 percentage points
```

**Related**:
- Issue #710: SOVA project failure rate audit
- Issues #687, #699: Timeout fix that resolved the systemic issue

## Screenshots

### `screenshots/capture.py`

Takes the pictures in `assets/screenshots/` that `README.md` and `docs/dashboard.md` show (#1587). Needs Google Chrome or Chromium, and takes well under a minute:

```bash
python3 scripts/screenshots/capture.py               # Retake all four pictures, each under 300 KB
python3 scripts/screenshots/capture.py --only work   # One of them
python3 scripts/screenshots/capture.py --serve       # Keep the demo dashboard open to look around
```

It installs SOVA into a new project in a temporary folder and starts a dashboard for it on a free port. HOME points into that folder too, so your project registry, settings, databases and running server are never touched. The issues, pull requests, runs and costs are invented (`demo_data.py`), and `gh` is a stand-in that answers from them (`fake_gh.py`), so nothing reaches GitHub. The sidebar shows the version `make next-version` prints; `--version` sets another.

When a page starts to read something new from GitHub, the script prints the calls the stand-in does not answer. Look at every picture before you commit it.

## Releases

### `changelog.py`

Generates `CHANGELOG.md` and the next release version from conventional commits (#1388). Run it through the Makefile:

```bash
make next-version              # e.g. 0.2.0: feat bumps minor, anything else patch, a breaking change major (minor before 1.0)
make changelog                 # Unreleased commits under "Unreleased"
make changelog RELEASE=0.2.0   # The same commits titled as release 0.2.0, when cutting it
```

Only `feat`, `fix` and breaking commits are listed, each entry once; subjects that carry no information (`issue 314`, an agent's `developer-<n>` placeholder, pre-push fixups) are dropped, and a doubly prefixed subject (`feat(#167): fix(x): ...`) is classified by its inner type. `RELEASE` must be newer than the latest tag, and a plain `make changelog` keeps an untagged release heading the file already has. The release procedure is in CONTRIBUTING.md, "Releases".
