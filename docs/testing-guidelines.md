# Testing Guidelines

Conventions and patterns for writing and running tests in the SOVA codebase.

## Running Tests

| Command | Purpose |
|---------|---------|
| `make check` | Lint + `make test-bash` + `make test-ci`, run before every push |
| `make check-fast` | Lint + only the test files the branch's changes select: the inner-loop check, not the gate (see "Fast Check" below) |
| `make test` | Bash + Python tests (local iteration, via `make test-py`) |
| `make test-ci` | The pytest invocation CI runs (coverage by default; the 3.14 leg clears `TEST_CI_COVERAGE`): used by both CI's test matrix and `make check` so neither can diverge from the other |
| `make test-py` | pytest suite only, tuned for local iteration (see below) |
| `make test-redundancy` | On demand: the suite once with per-test coverage, then a report of the tests that add no coverage of their own (see "Redundancy Report" below) |
| `make test-bash` | ShellCheck + `--help` on every script under `invariants/` and `.github/scripts/`; exits 1 when one fails (CI's Static Checks job runs it) |
| `make lint` | ShellCheck + Ruff (lint + format check) + `make lint-imports` + `make lint-js` (every classic script, the files a template loads with a plain `<script src>`, compiled with `vm.Script` as a browser parses it, and every other `static/js/` file with `node --input-type=module --check`, and each inline template `<script>` block (a classic block compiled as a browser script, with its Jinja stripped, once per rendering so that every branch of every `if`/`for` chain, nested chains included, is checked; a script inside an HTML or Jinja comment is skipped) by `.github/scripts/lint_inline_js.py`; `tests/test_dashboard_agents_modules.py` runs the same check under pytest, where a missing `node` skips locally but fails when `CI` is set; CI's Static Checks job also runs `make lint-js` directly). Node is a dev requirement for `make lint`. `make lint-imports` (part of `make lint`) runs the import-linter layers contract (`pyproject.toml`, `[tool.importlinter]`), which CI's Static Checks job also runs |

`make test-ci` runs `pytest tests/ -n auto -q --cov=sova --cov-report=xml --cov-report=term:skip-covered --cov-fail-under=94 --durations=25 --timeout=60` with `COVERAGE_CORE=sysmon` set (`--cov-fail-under=94` is the coverage floor, #1679: line coverage was 96% when it was set), and both CI and `make check` call this one target rather than each keeping their own copy of the invocation (#1209). CI runs it when the whole suite is due (which run that is: "CI Matrix and Opt-in Targets" below), once per Python version in its matrix (3.12 only on a pull request; 3.12 and 3.14 on a push to main, where a 3.14-only break reaches `main-red-alert`: the 3.14 leg was 28% of all runner-minutes in December 2026 and failed on its own once in 289 pull request runs, #1695), and the 3.14 leg runs it as `make test-ci TEST_CI_COVERAGE=`: the same tests, markers, timeout and duration budget without the coverage flags, since only the 3.12 leg's `coverage.xml` is uploaded (#1622). The leg that measures coverage is the matrix entry with `coverage: true`, which also gates the upload. Measured result (#1622): on `c261267a` (December 3, 2026), three paired local runs of the full suite on Python 3.14.10 with four workers took a median 232.4 s with coverage and 215.2 s without (7.4% less), with identical results in every pair (21,601 passed, 15 skipped). That is roughly 40 s per push on the 3.14 leg, or 2 to 3 runner-minutes per merged PR at the 4.2 CI runs per merge seen across #1605 to #1619 (88.8 CI runner-minutes per merge before the change). The wait for Integrate does not change, since the 3.12 leg usually finishes last; hosted 3.14 step times vary from about 390 s to 690 s, too widely for one run to show the saving. The full measurements are in #1622's pull request. `-n auto` shards across every runner core, `sysmon` (the sys.monitoring coverage core, valid on Python 3.12+ because no branch coverage is configured) costs about 11% against 47% for the default tracer, at a line rate within half a point of it, and `--timeout=60` restates the global `timeout = 60`, so `make test-py` and `make test-ci` time a test out at the same point. `coverage.xml` is uploaded as the `coverage-xml` artifact, which `.github/workflows/sonarcloud.yml` downloads from the triggering run via a `workflow_run` trigger on CI's completion, rather than re-running the suite itself (#1187). The pre-push hook in `.githooks/pre-push` runs `make lint` itself (so the same linters as CI, import-linter contract included, rather than its own subset) plus the invariant, permission and secrets checks (skipping the per-diff `no-double-dash`, `file-encoding` and `logger-name` runs, whose `--all` scans `make lint` already covers); it does not run pytest, so run `make check` (or `make test-ci`) before pushing.

`make test-ci`'s `-n auto` shards across every core unless `PYTEST_XDIST_AUTO_NUM_WORKERS` says otherwise, and `make check` keeps it so it never passes on an invocation CI wouldn't also pass on (#1209). SOVA bounds concurrent checks through that variable instead of the command (#1191, #1157). CI never sets it, so its runners keep every core.

**Where the cap is set.** `scrub_check_env()` (every check command a pipeline step runs, including the baseline runner, which receives the environment of the step's turn; the git `commit()`, `push()` and `preserve_partial_work()` helpers take the caller's `config`, the supervisor's rebase push and pre-push hook pass the project directory, and a call with neither reads the cap from the current working directory's config, which belongs to whoever runs it; a git-only call that runs no suite uses `scrub_orchestrator_env()`, a pure scrub with no cap), `agent_dispatch._run_agent_process()` (every agent it dispatches) and the dashboard's `start_command()` runtime spawn. Each sets the variable to `testing.check_workers` when that is non-zero, else to a share of the machine computed when the check or agent is spawned, and leaves an operator's own value alone.

**What the marker means.** Whenever SOVA sets the variable it exports `SOVA_WORKER_CAP_SOURCE` beside it, so a nested SOVA process can tell what kind of value it inherited. `config` (a parent's `testing.check_workers`) holds for the subtree, unless the nested project sets its own non-zero `testing.check_workers`, which wins (inheritance only replaces the computed default). `computed` was sized for the agents active when its process was spawned, so every nested check recomputes it from the live count: an agent started alone does not keep every core for an hour while later agents split the rest. A value with no marker is the operator's own: it wins over everything, unclamped. The `make check` an agent runs in its own subprocess still carries the share computed when the agent was spawned, since an external process's environment is not rebalanced; a running check is never rebalanced.

**The share.** `max(2, min(cpu_share, mem_share))`: `cpu_share` is the logical cores divided by the active agents, `mem_share` is the available memory minus a 4 GiB reserve, divided by the active agents and then by a 512 MiB per-worker estimate (module constants in `sova/utils/env.py`, tuned after measurement, no config key). Cores are logical cores (`os.cpu_count()`; this 14-core machine reports 10 performance and 4 efficiency cores).

**Counting the agents.** Machine-wide, from lease files in `~/.config/sova/leases/`: one lease is one pipeline (`<pid>-<uuid>.json`: pid, process create time and process name). `sova run` holds one for its whole run (including each run the watch loop starts, which is a `sova run` child), and `sova parallel` one per issue it runs concurrently, so a process running several pipelines counts as that many agents. The dashboard's command agents (`claude -p /<command>`, started by `start_command()`) are not a `sova run`, so the dashboard leases on the child's behalf (`acquire_lease_for(pid)`, written as `<pid>-<uuid>.supervised.json`) and releases it when it reaps the child; a `sova` or check inside that agent finds the lease by walking its ancestors and counts once with it. An env var (`SOVA_AGENT_LEASE_PID`) set by `sova run` makes a nested `sova` skip a second lease (honoured only while the pid it names is an ancestor, so a server an agent restarted, which inherits the marker and outlives the run, still lets its `sova run` children lease); `sova parallel` and the server do not set it, since the independent agents they spawn must lease for themselves.

Whether the caller is already counted is tracked per pipeline, not per process: the lease of the pipeline a task or thread belongs to is held in a context variable (asyncio tasks and `asyncio.to_thread` copy it), so a check inside a pipeline counts once with it, while a dashboard request handler in the same server process, which spawns an independent agent, adds itself as one more. A process that is a single pipeline (`sova run`) is counted whole. A lease whose pid is gone, whose create time differs by more than a second, or whose process name differs (a pid reused within that second) is stale and the next count deletes it, as is a corrupt one (a nonpositive pid included). A lease file that cannot be read, or whose process denies access (a pid reused by another user's process), is unknown rather than stale: it is kept, counted as one live agent and logged at DEBUG, and the other leases still count; only an unreadable lease directory degrades the value to the static split. Only SOVA-spawned runs count; an interactive Claude Code session does not.

**Logging.** Every decision is logged as `env.worker_cap` with a `source` (`computed`, `config`, `inherited`, `operator`, or `fallback`) and, when computed, the inputs, `limited_by` (`cpu` or `memory`, the tighter share) and a `floor_applied` flag (that share was below 2, so the floor decided). Real check and agent spawns log every source at INFO, so a slow check can be explained. The git `commit()` and `push()` helpers pass `quiet=True` to `scrub_check_env()`, which moves those lines to DEBUG (a hook that runs the suite is still capped); a `fallback` (leases or memory unreadable: the old `max(2, cpu_count // max_parallel_agents)`, with the reason in the log) is a WARNING either way.

**One full check at a time per machine.** Every full check a pipeline step runs takes a machine-wide turn first (#1749): `DevelopStep`'s check loop, the test baseline and `ValidateStep`'s regression run go through `full_check_turn()` (`sova/core/full_check.py`), which holds one kernel lock (`fcntl.flock` on `~/.config/sova/check-turn.lock`, `sova/utils/check_turn.py`) while the check process runs, and gives it back before any fix. "Machine-wide" means every project and run of one user account.

- **The wait costs the check nothing**: its timeout (`develop.check_timeout`, `testing.baseline_timeout`) starts once the turn is held, and the wait is left out of the step's deadline and the run's wall-clock limits (`ExecutionContext.step_clock_paused()`). The watchdog reads the waits back from the run's output (`parse_wait_line()`) and takes exactly those seconds off the time on the step, so the step's own time before a wait still counts. Only SOVA can report a wait: `OutputWriter.write_full_check_line()` writes these lines, and `write_line()` stores any other text that starts like one (an agent's own output) quoted with `> `. The develop loop's `max_fix_time` leaves out the same waits (`ctx.check_wait_seconds`).
- **The wait is visible**: the run's output names the run that holds the turn, repeats that about once a minute, and says how long the wait took. An agent's own check names the run that started the agent (`SOVA_CHECK_TURN_OWNER`).
- **The wait is bounded**: after `develop.check_queue_timeout` (7200 s) the check is not started. The develop step fails with `check_queue_timeout (...)`, never `check_timeout`, and is not retried; a baseline or regression run is "not measured". Waiters are not served in order.
- **Release is automatic**: the kernel drops the lock when its holder exits, even by SIGKILL, and no child inherits it. The lock file is never deleted; its content only describes the holder. A check started inside the holder's check (`SOVA_CHECK_TURN_PID` names an ancestor) runs without waiting.
- **The holder gets the share of a single check**: in "The share" above, the active agents count as 1. `testing.check_workers` and an operator's own value still win.
- **No lock, no wait**: when the lock cannot be taken for a technical reason (an unwritable home, a sandbox that forbids writing there, no lock support), the check runs without it at the per-agent share, and the log and the run's output say why.
- **An agent's own whole-suite run**: `make check-fast` runs it through `sova checks turn` when the selector picks the whole suite and `SOVA_AGENT_RUN` is set. An agent's shell call has a time limit, so this waits 60 s at most, then prints NOT RUN, names the holder and exits 75 without running a test. Under `make` that is a failed target, so nothing is recorded as passed. The wait is announced to the step that started the agent (a file in the folder `SOVA_CHECK_WAIT_DIR` names), which pauses the agent's timeout and the step's deadline meanwhile (`agent_waits_excluded()`), up to `develop.check_queue_timeout` in total per agent call. `/develop`, `/simplify`, `/review` and `/address-pr` tell the agent to run the changed files' tests instead and to report such a check as NOT RUN, never as passing. A stopped `sova checks turn`, or one whose check a signal killed, ends the check and every descendant it has seen (`ProcessTree`, SIGTERM, then SIGKILL after 2 s) before it gives the turn back; after a normal exit a background process the check left running stays.
- **Never queued**: targeted test runs, git hooks, CI, and anything a person starts by hand. Nor is a full check command an agent runs itself (`make check` in `/pr` or `/develop-full`, or the check command of a project with no `fast_check_cmd`): there the full check is the agent's own gate, so a NOT RUN after 60 s would block it, and it can still overlap a check that holds the turn.

**Measured, and not.** On a 14-core Apple Silicon machine on 2026-11-10, alongside another session's suite run (#1159): one `make check` took 133 s at `-n auto` (14 workers, one agent) and 345 s at 4 workers; three concurrent runs at 4 workers each (SOVA's split for three agents) took 481 to 509 s at a peak 1-minute load of 29, against 384 s and a peak load of 51 for three at `-n auto`. That machine has room for concurrent checks; a small one does not, and a check slowed by other checks was killed at its timeout there, hence the turn. The turn was measured on 2026-12-23 on the same 14-core machine (48 GB), with a 727-test sample pinned to its 4 efficiency cores (`taskpolicy -b`) as a stand-in for a small machine, one run, other agents active: two started together at 2 workers each both took 88 s; in turns at 4 workers each ran for 50 to 53 s, and the second finished 111 s after the start. So the turn shortens each check's own duration, the figure its timeout sees, and does not promise that two checks finish sooner together. Not measured: two whole `make check` runs on a machine with 16 GB or less, before and after, where memory pressure adds to the slowdown; #1749 asks for that figure. The 4 GiB reserve, the 512 MiB per worker and the use of logical rather than performance cores also remain estimates.

**A fixed `-n` is lowered to the cap.** Only `-n auto` (and `-n logical`) follows the variable, so an agent that runs `pytest -n 8` would ignore it. Under SOVA (the variable set to a positive integer), a `pytest_cmdline_main` wrapper in `tests/conftest.py` lowers a fixed `-n` above the cap to the cap and prints one line on stderr naming both counts; it never fails the run. `-n auto`, `-n 0`, no `-n`, and a count at or below the cap are unchanged, and with the variable unset (CI, a terminal) a fixed `-n` is honoured as given (#1713). That hook covers this repository only. In every project, the headless preamble (`_HEADLESS_PREAMBLE_CORE` in `sova/ipc/runtime.py`) tells each agent to use `-n auto` or no `-n`, never a fixed count.

A `make check` you start by hand outside SOVA still uses every core: set the variable yourself, or use `make test-py` directly for local iteration when several pipeline steps may be running checks at once: it deselects the `runtime` and `evaluation` markers CI does run (an `evaluation` test is kept out of CI only by its own env-var `skipif`, exactly as `codex_smoke` is), caps each test at the same 60s as `make test-ci`, and uses the Makefile's `PYTEST_WORKERS` variable (default 2: `PYTEST_WORKERS ?= $(or $(PYTEST_XDIST_AUTO_NUM_WORKERS),2)`) instead of `-n auto`, overridable via `make test-py PYTEST_WORKERS=4` or the pytest-xdist-native `PYTEST_XDIST_AUTO_NUM_WORKERS` environment variable. Measured on a 14-core Apple Silicon machine: a single `make test-py` run at the default of 2 workers completes the full suite (11484 passed, 7 skipped) in about 378s wall time; two concurrent `make test-py` runs (4 pytest-xdist workers total) each complete in about 333s (#1156).

## Fast Check

`make check-fast` is the inner-loop check: `make lint`, then only the test files `scripts/affected_tests.py` selects for the files the branch changed against its merge base with `origin/main` (committed, staged, unstaged and untracked; `make check-fast CHECK_FAST_BASE=<ref>` names another base). SOVA's own `/develop`, `/simplify`, `/review` and `/address-pr` run it as their fast check (`fast_check_cmd`, pinned in `sova/commands/self_render.py`). It is not the gate: the whole suite still runs once per change in `DevelopStep`'s own gate and in `/pr` (both `make check`), and in CI before the merge.

A changed file selects tests by the first rule that applies:

| Changed file | Selects |
|--------------|---------|
| Any `conftest.py` or `tests/**/__init__.py`, `pyproject.toml`, `uv.lock`, `Makefile`, a pytest or coverage config file (`pytest.ini`, `setup.cfg`, `tox.ini`, `.coveragerc`), a workflow file | The whole suite |
| A test file | Itself |
| A `sova/` module | Every test file that imports it or names it in a dotted string (a `patch()` target); with none, the tests of the modules that import it; with none of those either, the whole suite |
| Another file under `tests/` (a helper module, a fixture file) | The test files that name it, else the whole suite |
| Documentation (markdown outside a commands, skills, personas, guidelines or plugins directory, the rule `.github/scripts/detect-code-changes.sh` uses) | The test files that name it; none is fine, and then no test runs. A doc a test checks (an instruction file's size cap, a doc's required headings) runs that test, which is narrower than issue #1695's "a documentation-only change runs no tests": such a test fails on the doc edit alone, so skipping it would only move the failure to `make check` |
| Anything else (a template, a script, a command file) | The test files that name it, else the whole suite |

A test file names a file when the file's name, or two adjacent parts of its path, appears in the test file or in a `tests/` helper module it imports (by dotted name, `from tests.x import`, or a relative import, and the helpers those helpers import; helpers are told apart by path, so two `helpers.py` in different directories do not mix) (`"a" / "b"` path joins are read as `a/b`). The selector's own test file, whose miniature repository spells out made-up paths, is matched by name only for a change to the selector itself. A change that cannot be read (no base ref, a git failure) selects the whole suite, never nothing, and so does a selector that crashes or finds itself under a Python older than 3.9 (it runs under the system `python3`, so needs no more), which it names (`make check-fast` warns and runs `tests/`); selected files that collect no test (a new, still-empty test file) pass with a note instead of pytest's exit code 5. The script prints each selected test file with the changed file that selected it.

What it does not do is follow a change through the modules that call the changed one: a test that reaches the change only indirectly is not selected, which is why the whole suite still runs before a change lands. When a failure shows up only in `make check` or CI, the usual cause is a test that exercises the module without naming it.

Measured (#1695, 2026-12-11): replayed over the 311 commits on main since 2026-11-20 (`python3 scripts/affected_tests.py --backtest --since 2026-11-20 --junit <JUnit report of a full run>`), a change selects a median 21% of suite time (mean 31%; the whole suite for 12% of commits), and the non-test files of a commit alone select 92% of the test files that changed with it (823 of 898, re-measured after the selector learned nested test directories and path-keyed helpers). A JUnit `classname` is attributed to the longest dotted prefix that is a test file, so time in a nested directory such as `tests/runtime/` counts. The whole suite took 184 s wall time on a 14-core machine with 8 workers (23,977 tests, load average about 4.5), and its summed JUnit test time was 1,331 s, against the 1,366 s baseline of 2026-12-11: this branch adds the fast check and drops 3.14 from pull requests, and does not speed up the slowest tests themselves.

## CI Matrix and Opt-in Targets

Which run executes which tests (#1746):

| Run | Tests | Name of the test job |
|---|---|---|
| Pull request without the `full-ci` label | The test files `scripts/affected_tests.py --files` selects for the pull request's changed paths, both names of a rename included | `Python Tests (selected)` |
| Pull request with the label: adding it, and every push while it is on | The whole suite (`make test-ci`), for a docs-only change too | `Python Tests` |
| Push to main | The whole suite on 3.12 and 3.14 | `Python Tests`, `Python Tests (py3.14)` |

- **The gate is a full run**: the main-protection ruleset requires `Python Tests` by exact string, and only a run of the whole suite carries that name, so a head whose suite has not run cannot merge. `sova pr wait-ci` (in `/integrate-pr`) adds the label, which is this repository's `ci.full_suite_label`, and waits for the run it starts. That setting lives in each checkout's untracked `.claude/sova.db`, so set it once per machine, in the primary checkout: `sova config set ci.full_suite_label full-ci` (`sova config get ci.full_suite_label` prints it, `gh label list --search full-ci` shows the label). Without it `wait-ci` adds no label, and every integration waits for a `Python Tests` check that never registers. The test job of a labelled run asks neither the docs-only detector, whose baseline can be a green selected run of the same head, nor the selector. Remove the label to get selected runs back when more pushes follow.
- **A selected run is a hint**: the selector misses tests that reach a change only indirectly (see "Fast Check"). It runs the whole suite, still as `Python Tests (selected)`, when the changed paths cannot be read, when the selector fails, prints nothing or prints `tests/`, and when the selected files hold no test. The job summary says how many test files it ran (0 when no test reads the changed docs, or when the tree already passed), or that it ran the whole suite. Its `coverage.xml` is partial, so the coverage floor does not apply and the new-code coverage SonarCloud shows can be too low until the labelled run.
- **Every label starts a run**, in its own concurrency group, so `.github/dependabot.yml` sets `labels: []`. Nothing cancels such a run, which costs runner minutes in two cases: after a newer push, the full run the label started on the old head still finishes, and any other label added while `full-ci` is on runs the whole suite again, so add other labels first.
- **Two jobs per pull request** (#1679): `Static Checks` (detection, gitleaks first, before any step runs pull request code, then ShellCheck and `make test-bash`, lint-js, lint-tree, frontmatter, the invariants, Ruff, the import contract and the wheel) and the test job. GitHub rounds each job up to a whole minute, and from December 1 to 11, 2026 the seven small jobs they replace ran 1.67 real minutes per pull request run but counted as 7.09.
- **Job names**: the test job's name references the matrix, so GitHub appends no `(<matrix value>)` to it. The matrix, `-n auto` and the `coverage-xml` artifact are described above; the artifact is uploaded from the `coverage: true` leg (3.12) only.
- **Docs-only change without the label**: only the test files that name a changed doc run (`scripts/affected_tests.py --files`, fed the paths the detector judged), without coverage. Without that list the change counts as a code change. When the selector fails or answers `tests/`, the whole suite runs as `make test-ci`.
- **Opt-in, real-money targets**: `make test-codex-smoke` (shells out to a real `codex` CLI) and `make test-evaluation` (runs the model-evaluation fixture matrix against a live LLM provider; see `docs/model-selection-architecture.md` section 2.11). Neither is kept out of CI by its marker: CI collects both and each is skipped only by its own env-var `skipif` (`SOVA_CODEX_SMOKE`, `SOVA_EVAL_LIVE`). `make test-py` deselects `evaluation` but not `codex_smoke`, which its own `skipif` handles.

## Re-run and Flake Record on Main

On a push to main, `.github/scripts/rerun-failed-tests.sh` runs the command of `make test-ci` and, when 1 to 5 tests failed, runs only those once more (`pytest tests/ --lf --lfnf=none`, one process, the same warning filters) (#1738). A pull request never re-runs: no job there may write the record, so a pass would hide the flake.

- **Recovered**: the job is green, and each test gets a warning annotation, a job summary line and an entry in the `flaky-tests-py<version>-attempt<n>` artifact, which `main-red-alert` records on the test file's `flaky-test` issue. `coverage.xml` stays the first pass's.
- **Still red, with no flake recorded**: a test fails again, is skipped or is not found on the re-run; more than 5 failed; a file could not be collected; the session reported a problem outside any test (a shared `/tmp` path changed, a stray `gh` or agent CLI); the first pass is under the coverage floor; or pytest exited with anything but 1. The script runs the recipe `make -n test-ci` prints, because `make` itself turns every pytest exit status into 2.
- **Fix the flake, not the signal**: never answer a `flaky-test` issue with a retry, a skip or a wider `filterwarnings` ignore.

## Framework Configuration

```toml
# pyproject.toml
[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
asyncio_default_fixture_loop_scope = "function"
timeout = 60
```

`asyncio_mode = "auto"` means all `async def test_*` functions are async tests automatically: no `@pytest.mark.asyncio` needed. `asyncio_default_fixture_loop_scope` must stay set: left unset, pytest-asyncio warns while pytest configures, and from pytest 9.2 on the `filterwarnings = ["error"]` entry turns that warning into a session abort before any test runs (`tests/test_pytest_config.py` guards it). `timeout = 60` caps every test; a test whose runtime scales with the repository rather than with one unit of work needs an explicit `@pytest.mark.timeout(N)`, which overrides both this value and any `--timeout` passed on the command line, and a `slow(reason=...)` marker (see "Duration Budget"). A whole-tree scan belongs in `make lint-tree` instead. Dependencies: `pytest`, `pytest-asyncio`, `pytest-cov`, `pytest-timeout` (the `timeout` setting and `--timeout`), `pytest-xdist` (`-n auto`), `httpx` (ASGI testing), `aiosqlite`.

## Duration Budget

`tests/duration_budget.py` (loaded through `tests/conftest.py`'s `pytest_plugins`) fails any test whose own setup, call and teardown time exceeds `SOVA_TEST_DURATION_BUDGET` seconds, with the measured split in the failure. CI sets it to 12 on the "Run tests" step of both matrix legs, about 1.5 times the slowest unmarked test measured on six green main runs (7.7 s on 2026-12-10 and 11, #1680); it is unset locally, where timings swing with whatever else the machine runs, so a local run never fails on duration. Reproduce a CI failure with `SOVA_TEST_DURATION_BUDGET=12 make test-ci`. An over-budget test is reported as an error at teardown, the point where its whole cost is known. The count is the test's own cost, so it does not depend on which test xdist schedules first: setup leaves out fixtures wider than `function` scope (a per-module app, a session DB template), and teardown is counted only when the next test is in the same module or class (otherwise the report also holds the wider fixtures' teardown, so the last test of a module escapes the teardown half). A test that is slow by nature carries `@pytest.mark.slow(reason="...")`, which exempts it; a `slow` marker without a reason fails the test everywhere, with or without the budget, so `make check` matches CI. Prefer making the test fast: a test that waits out a real timeout patches the constant down instead (`tests/test_shell_timeout.py` patches `sova.utils.shell._KILL_TIMEOUT_SECONDS` to 0.05 s rather than waiting the real 5 s). The budget is separate from `timeout = 60`, which kills a hung test rather than flagging a slow one.

## Test File Layout

All tests live in `tests/` as flat modules, with one subdirectory: `tests/runtime/` holds the `@pytest.mark.runtime` process-lifecycle tests and the opt-in Codex smoke test, with its own `conftest.py`. The one flat-module exception is `tests/conftest.py`, which holds only autouse isolation fixtures and a small set of fixtures/helpers shared across many test modules (`reset_db_rows`, `dashboard_app`, the dashboard `client`/`client_no_raise`/`session`/`seed_data`, `seed_config`, `csrf_request_headers`, the process-boundary fakes `fake_runtime`/`fake_gh`/`fake_provider`/`git_project`/`project_agents`/`quiet_logs`, `InvariantRepo`/`invariant_repo`/`invariant_history`): it does not host per-file-only fixtures or helpers, those stay in their own test modules. A non-fixture helper shared by several test files lives in one helper module under `tests/` (`process_fakes.py`, `core_helpers.py`, `dashboard_helpers.py`); a new test file imports a shared helper from one of these modules, not from another test file.

| Test file | Source package | Approx tests |
|-----------|---------------|--------------|
| `test_dashboard_app.py`, `test_*_api.py` (`runs_costs`, `work`, `agents`, `handoff`, `settings`, `setup`, `connections`, `roles`, `prs`) | `sova/dashboard/routers/` and the services behind them | ~585 |
| `test_agent_lifecycle_{start,gates,finalize,shutdown}.py`, `test_agent_outcome_validation.py`, `test_agent_output.py` | `sova/runs/*.py` | ~360 |
| `test_workflow_engine.py`, `test_core_context.py`, `test_{sync_assess,develop,commit_validate,pr,review}_steps.py`, `test_monitor_ci_step.py` | `sova/core/` | ~630 |
| `test_cli_pr.py`, `test_cli_run.py`, `test_cli_commands.py` | `sova/cli/commands/{pr,run,commands}.py`, behavioural through `CliRunner` | ~70 |
| `test_roles.py` | `sova/roles/` | ~381 |
| `test_agent_recovery.py` | `sova/runs/recovery.py` | ~92 |
| `test_git.py` | `sova/git/` | ~219 |
| `test_cli.py` | `sova/cli/` | ~137 |
| `test_ipc.py` | `sova/ipc/` | ~251 |
| `test_adapters.py` | `sova/adapters/` | ~104 |
| `test_config.py` | `sova/config/` | ~147 |
| `test_agent_handoff.py` | `sova/runs/handoff.py` | ~24 |
| `test_agent_pool.py` | `sova/runs/pool.py` | ~17 |

Plus: `test_batch_service.py`, `test_commands.py`, `test_db.py`, `test_external_reviews.py`, `test_harden.py`, `test_jira_adapter.py`, `test_personas.py`, `test_lifecycle.py`, `test_llm.py`, `test_mcp.py`, `test_scheduler.py`, `test_settings_meta.py`, `test_spec.py`, `test_utils.py`.

Tests use classes to group related assertions. A fixture several files use goes in `tests/conftest.py`; a non-fixture helper they share goes in a helper module and is imported. One a single file uses stays in that file, and none is copied.

## Faking the Process Boundary

A test of a command, a route or a service fakes only what crosses the process boundary and runs everything between that and the test unpatched, against a real `tmp_path` project, a real git repository and a real database. The fakes live in `tests/process_fakes.py` and are handed out by fixtures in `tests/conftest.py`:

- `fake_runtime`: the one fake `AgentRuntime`, installed as the process-wide runtime (`set_runtime()`), with `spawn_calls`/`last_spawn` and processes that stay alive until `finish()`. Every test that needs a coding agent takes it instead of building a `MagicMock` runtime, so a runtime contract change is made in one place. `fake_provider` is the same for the text-only `LLMProvider`.
- `fake_gh`: a scripted `gh` executable at the front of `PATH` for that test only (`monkeypatch.setenv`, a per-test stub directory). `respond(*match, stdout=, stderr=, returncode=, delay=)` adds a rule (the first match on the space-joined arguments wins), `calls` records every invocation, and a call no rule matches exits 1 naming itself, so an unscripted call fails visibly.
- `_no_real_gh` (autouse, every test): a real `gh` process is refused at `subprocess.Popen`, which every subprocess helper and `asyncio.create_subprocess_exec` end in, and at `os.system`, `os.posix_spawn` and `os.posix_spawnp`, whether `gh` is the program (`executable=` too), the command behind a wrapper (`env`, `timeout 5`, `nohup`, `rtk`, `xargs`) or a command in a shell string (`sh -c "gh ..."`, `bash -euo pipefail -c ...`, `shell=True`). `os.exec*` is not covered (it would replace pytest itself). `pytest_configure` installs the refusal for the whole session, so a background task or thread that outlives its test, or a session fixture, is refused too. The test fails at teardown naming the command and its `sova/` callers, even when the code swallowed the refusal; a start refused between tests fails the next test to finish, and one after the last test fails the session. A `gh` that resolves to another file (the `fake_gh` stub) is allowed. Mock the `gh` helper the code under test calls (`resolve_gh_env`, a `sova.git.pr` reader, the adapter method) instead; an agent-start test takes `no_launch_gh` (or `no_pr_head_gh`), adding `launch_read_through_gh` when it scripts the launch issue read on `fake_gh`, and a recovery or downgrade test `no_tracker_rollback`, whose real `rollback_issue_state()` rewrites the issue's state labels. A test that ran the real `gh` labeled live issues in review in November 2026 (#1425).
- `_no_real_side_effects` (autouse, every test, #1680): the same `Popen`, `os.system` and `posix_spawn` guards refuse the real `claude` or `codex` (one a test put first on `PATH` is a stub and runs; a `PATH=` the command line sets, as in `env PATH=R codex`, decides the lookup) and a `git push` to a remote that is not a local path after git's `insteadOf`/`pushInsteadOf` rewriting (a bare `origin` in `tmp_path` is fine), and `socket.connect`/`connect_ex` refuse a TCP or UDP connection to anything but loopback, `0.0.0.0` or `localhost`; AF_UNIX sockets and the in-process ASGI transport are untouched. A refusal raises `RealAgentSpawnError`, `RealGitPushError` or `RealNetworkError` and fails the test at teardown even when the code swallowed it. A test that needs the real thing opts in with `@pytest.mark.real_agent_spawn`, `real_git_push` or `real_network` (registered in `pyproject.toml`). A test that reaches an availability probe (`sova doctor`'s checks, the Connections catalog) takes `stub_agent_clis`, which puts a `claude` and a `codex` answering `--version` first on `PATH`, so the result does not depend on what the machine has installed. `tests/conftest.py` sets `LITELLM_LOCAL_MODEL_COST_MAP`, since LiteLLM's first import otherwise fetches its price table from GitHub.
- **Signing and the agent sandbox** (#1766): `tests/conftest.py` turns commit and tag signing off for every git call through `GIT_CONFIG_COUNT`, so no test asks for the operator's key. A test that needs a Unix socket, a local port, `ps` or a browser carries `@skip_in_agent_sandbox("a local port")`: it skips, with that reason, only when an agent runs it inside Claude Code's sandbox (`SANDBOX_RUNTIME` is set), and still runs in CI and in SOVA's own check.
- `_isolate_git_location_env` (autouse, every test, #1680): removes every name in `sova.utils.env.GIT_LOCATION_VARS` (`GIT_DIR`, `GIT_WORK_TREE`, ...), so a suite run from a git hook or `git rebase --exec` cannot point a test's git call at the launching repository (one such `git init --bare` turned the primary checkout bare). A test that needs one sets it in its body. `InvariantRepo` drops them from its own environment too, since its session template is built before any function fixture runs.
- `_isolate_planner_health` (autouse, every test): clears the supervisor planner's in-memory health counters and failure runs (`sova/supervisor/decisions.py`) before and after the test, since any test that drives a planner fills them.
- `_collect_garbage_on_ci` (autouse, CI only): once every other function fixture of a test is torn down, drops the test's fixture values and runs `gc.collect(0)`, so an unclosed connection or file warns (and, under `filterwarnings = error`, fails) on the test that leaked it rather than on whichever test the collector next interrupts. Its companion `_collect_module_garbage_on_ci` collects once per module, after the module's fixtures are torn down, so what they leak, and what a test leaked past the first collection, fails the module's last test; it then calls `gc.freeze()`, so the next module's collection scans only its own objects. Never unfreeze there: rescanning every earlier module's survivors took about 400 s per CI worker (#1745). `_collect_frozen_garbage_on_ci` unfreezes and collects the whole heap once, at the end of a worker's run, so an error there on the worker's last test can be a leak from any earlier module: one that something kept alive past its module's end, or one held in a reference cycle by an object already frozen when the module ran (a list built at import). Local runs skip all three to keep their wall time; set `CI=1` to reproduce a leak. `TestLeakedConnectionOnCi` (`tests/test_isolation_guards.py`) leaks on purpose in each of these ways.
- `git_project`: a real repository on `main` with one commit, set as the working directory, with background maintenance off (below). `add_origin()`, `add_issue_worktree()` and `git()` in `process_fakes.py` build on it.
- `project_agents`: a real `ProjectAgents` for `git_project`, registered as the dashboard's default pool, so `start_agent()` and `start_command()` run unpatched (`TestStartCommandWorktreeResolution` is written this way).

Rules for such a test:

- **The `start_agent()` and finalize tests have a shrink-only list of private-name patches.** `tests/test_lifecycle_private_patch_ceiling.py` reads the `patch`, `patch.object`, `patch.multiple` and `setattr` calls in `tests/test_agent_lifecycle_start.py` and `tests/test_agent_lifecycle_finalize.py` whose target starts with `_` (positional or keyword targets, `patch` under an alias), and fails on any name not in `ALLOWED_PRIVATE_PATCHES` or on a listed name no longer patched (remove its entry in the same change). The lists are empty and `_DB_TERMINAL_POLL_INTERVAL` (the finalize file lowers a wait with no public seam), so swapping that patch for another private one fails too: the tests take `project_agents`, `fake_runtime` and `fake_gh`, assert on the `TaskRun` row and the handoff file (`TestStartAgentRecordsTheRun`, `TestAFinishedAgentIsFinalized`), and patch only a public seam (`spawn_direct`, `get_runtime`, `get_session`) for a failure no fake can provoke.
- **Never assert on elapsed wall-clock time.** `assert elapsed < 0.1` fails on a loaded runner. Inject the clock where the code accepts one; otherwise make the slow dependency wait on an event that is never set and assert the order of events (the answer arrived while the dependency was still waiting). A `wait_for` around such a wait is only a ceiling that turns a hang into a failure, never what the test passes on, and gets a generous value (30 s). The one exception is a regex or parser complexity check against hostile input (a ReDoS test), where the elapsed time is the property under test.
- **Do not patch a private helper or a module-level function inside `sova/cli/commands/` or `sova.runs.lifecycle`.** Patching `_resolve_issue_worktree` or `get_runtime` makes the test assert the patch. If a branch cannot be reached through the command, report it rather than patching to reach it.
- **Assert on the stream that carries the contract.** `CliRunner` captures stdout and stderr apart. A command's Rich console writes to stderr, so a message is asserted on `result.stderr`, while `linked-issues` (JSON) and `pr-verdict` (one word) are asserted whole on `result.stdout`. The suite's logging goes to stdout, so a test that asserts stdout whole takes `quiet_logs`; a test that needs a log event uses `structlog.testing.capture_logs()`.
- **Take `no_cli_provider_init` in a CLI test.** Without it the root callback builds the real provider from the checkout's config and the test spends real money.
- **`sova run` needs its own database file.** The command's `init_db()` builds a fresh engine, which for the shared `sqlite+aiosqlite://` database is a fresh empty database, so rows seeded before the command ran are gone. Point `SOVA_DATABASE_URL` at a file under `tmp_path` and take `_dispose_project_engines` (see `tests/test_cli_run.py`). `quiet_logs` also replaces `setup_logging()`, which would otherwise leave every module logger first used during the run bound to the closed `CliRunner` stream.
- **A signal-driven command** (`sova watch` stops on SIGINT, `sova run` on SIGTERM) is driven with `send_signal_when()`, whose condition must be true only after the command has installed its own handler. `sova watch` installs none: it relies on `asyncio.run()` turning SIGINT into a task cancellation, which needs the inherited SIGINT handler to be Python's default, so a worker that ignores SIGINT runs that test into its timeout.
- **A no-raise test must assert something observable**: a return value, a state change, a recorded call that is the contract, or a log event. Absence of an exception does not show that an error was swallowed.

## In-Memory Database Fixture

Request the shared fixture; do not build an engine per test:

```python
# Whole module (replaces the old autouse per-file setup_db fixture)
pytestmark = pytest.mark.usefixtures("reset_db_rows")


# Or one class / one test
@pytest.mark.usefixtures("reset_db_rows")
class TestSomething: ...
```

`tests/conftest.py` builds the schema once per pytest-xdist worker
(`_shared_test_db_engine`, session-scoped) and `reset_db_rows` deletes every row
from every table before each test, in reverse `Base.metadata.sorted_tables`
order. The trade is speed: an `init_db(run_migrations=False)` plus `close_db()`
cycle measures 22.7ms against 3.2ms for the delete sweep, and the migrated files
previously spent more wall-clock in fixture setup than in their own test bodies
(issue #1189). `tests/test_shared_db_fixture.py` guards the isolation
guarantee and the self-heal path below.

What `reset_db_rows` does beyond deleting rows, and why:

- Re-pins `sova.db.session`'s `_engine`/`_session_factory`/`_engines` globals and `SOVA_DATABASE_URL` on every test, not once. A test that calls `init_db()`/`close_db()` itself (`tests/test_db.py`, or any CLI command under test, which calls `init_db(project_dir)`) rebinds those same module globals
- Sets the env var through the test's own `monkeypatch` fixture, never raw `os.environ`. A hand-rolled restore in a `finally` block is unsafe when the test body also calls `monkeypatch.setenv("SOVA_DATABASE_URL", ...)`, because pytest does not guarantee teardown ordering between the two
- Treats `OperationalError` on the sweep as a disposed engine (for `sqlite+aiosqlite://` with no path, disposal discards the database itself, so the next checkout silently opens a fresh schema-less one), recreates the schema, then **retries the sweep**. The retry is deliberate: an `OperationalError` from any other cause rolls the first sweep's deletes back, so swallowing it would hand the test a half-populated DB
- Gives the shared connection a fresh `_execute_mutex`. SQLAlchemy's asyncio adapter serializes statements on a connection through an `asyncio.Lock`, which binds to the running loop the first time two coroutines contend for it; every test runs on its own loop, so a test running queries concurrently would otherwise break the next one that does ("is bound to a different event loop"). When an earlier test abandoned a task mid-query, so the lock is still held or the connection's worker thread is dead or does not get through its queue within a second, it replaces the connection and logs a warning. That is a backstop which runs at the next test's setup, too late for a task that is cancelled mid-query as its own test's event loop closes: that can hang the worker there, or fail the next test with an unclosed-connection warning. So a test that starts a background task must release and await it on every exit path (`_in_background()` in `tests/test_conversation_proposals.py`)
- At teardown, awaits pending feed-persistence tasks (`drain_feed_persist()`) and disposes every engine other than the shared one (a CLI command's `init_db(project_dir)`, a `get_session(project_dir)` per-project engine). A task pytest-asyncio cancels mid-query at loop close, or an engine dropped without `dispose()`, leaves its connection to the garbage collector, which cannot close an async connection and warns on whichever later test is running

The shared engine is forced onto `StaticPool` (one physical connection for every checkout), so every session opened against it within one test shares that single connection, and therefore one transaction, with every other session opened in the same test: an uncommitted write in one session is visible to a second session opened in the same test, that second session's `commit()` persists it, and a later `rollback()` on the first session cannot undo it. A test asserting commit/rollback semantics specifically, or "the failure path leaves no row behind", cannot be migrated onto this engine and still mean what it asserts; give it its own engine instead (see below).

### Tests that call `init_db()`/`close_db()` themselves

No test file keeps a per-test engine fixture. Where `init_db()`, `close_db()` or engine disposal is the thing under test (`tests/test_db.py`), the test calls it against its own `tmp_path` and clears `SOVA_DATABASE_URL` with `monkeypatch.delenv`. Its `close_db()` disposes the shared engine too, and the next test's sweep recreates the schema. A test whose background task outlives its event loop (the real `start_agent()` calls in `tests/test_agent_lifecycle_start.py`) can invalidate the shared connection in the same way, with the same recovery.

A test that reads its own project's database through the sync config loader (`load_config(tmp_path)`, `read_stored_settings()`) cannot use `reset_db_rows`: that pins the shared engine, which the sync bridge does not read. Its `get_session(project_dir=tmp_path)` writes still open a per-project engine that leaks a connection into a later test's warnings, so dispose the `sova.db.session._engines` entries whose URL contains `tmp_path` in a fixture: request the shared `_dispose_project_engines` from `tests/conftest.py` (`@pytest.mark.usefixtures("_dispose_project_engines")`), never `close_db()`, which disposes the shared engine too.

Never assign to, pop, or `setdefault` `os.environ["SOVA_DATABASE_URL"]` directly: use `reset_db_rows`, or `monkeypatch.setenv`/`delenv`. The old per-file fixtures popped the variable at teardown, which removed it for the next test in the worker. `pytest_runtest_setup` in `tests/conftest.py` fails every test of a module that does it.

A test whose code path reaches the DB at all, even only through `FeedService.emit()`/`emit_safe()` (e.g. `start_agent`, `start_batch`, rate-limit tracking), should request `reset_db_rows`, so the teardown drain runs. A test that emits and then queries feed rows also needs `await drain_feed_persist()` in its body, before the query: `emit()` schedules the write in the background.

### Migrated database templates

Running every migration on an empty SQLite file takes seconds, so a test that only needs a migrated database starts from a copy of one:

- `migrated_db_from_template` (`tests/conftest.py`): wraps `sova.db.session._run_migrations()` so that, when the file about to be migrated is missing or empty, a copy of a database the real migrations brought to head is written there first (built once per xdist worker when a test first requests it, in a fresh `python` subprocess under the fixed `TEMPLATE_BUILD_ENV` and a private HOME and XDG tree, so no patch or environment change the requesting test holds reaches the build and nothing is written outside the template's directory; the fixture then checks that alembic's `command.upgrade` built it, that it is stamped at the scripts' head and that no `-wal`, `-shm` or `-journal` file is left beside it); the real `_run_migrations()` then takes its at-head fast path and the wrapper returns `True`, as a fresh build does. The check and the copy have no `await` between them, and the file is created owner-only. Each test gets its own copy, a database that already holds tables is migrated for real, and the template is never opened by an engine. A module that only needs a migrated database takes it with `pytestmark`, and only when its tests open a new SQLite file: one whose tests use `reset_db_rows`'s shared in-memory database, or no database, never takes the copy path, and the fixture would only charge the template build to its first test. A module that exercises the migrations themselves, patches `alembic.command.upgrade` or asserts the fresh-database path must not. A copy skips the upgrade, backup and lock path a first-ever migration runs, so a test about that path starts from an empty file instead.
- `db_at_revision(path, revision)` (`tests/test_db.py`): copies a database `alembic command.upgrade` built at that revision to `path`, so a migration test replays only the migration it is about, which still runs for real on its copy. The revisions a test may ask for are `TEMPLATE_REVISIONS`; all of them are built before the first request, in one subprocess under `TEMPLATE_BUILD_ENV` and a private HOME (each from the nearest lower one), and each is checked to leave no file beside it. A copy gets the permissions `shutil.copyfile` gives a new file, not the owner-only mode the conftest wrapper sets.

## Shared Test State

Build expensive state (a git repository, a migrated database) once and hand each test a copy, instead of building it per test. The rules:

- A test that writes to the state, even through a cache, an environment variable or the working directory, gets its own copy (`invariant_repo`, `invariant_history`, `copy_git_template()`, `migrated_db_from_template`, `db_at_revision`). A template is never handed to two tests to mutate; each template fixture snapshots its tree and fails the session if a test changed it.
- Widen a fixture's scope only for state no test changes (the per-module `dashboard_app`).
- Templates are built per xdist worker under `tmp_path_factory`, never in the working tree, and run the same git commands, identity and branch setup and the same migration chain the per-test setup ran. A copy is not identical to a fresh build in four ways: a build runs under `TEMPLATE_BUILD_ENV` and not the test's environment; `tests/test_check_cache.py`'s `_build_repo` calls `subprocess.run` where it used `sova.utils.shell.run`; a copied database takes the at-head path of `_run_migrations()`; and a `db_at_revision` copy has default file permissions. A build never runs under the environment of the test that first asks for it: `TEMPLATE_BUILD_ENV` (`tests/conftest.py`, `os.environ` taken at import, without `GIT_LOCATION_VARS` and `SOVA_*`) is the base, a git build adds `NO_BACKGROUND_MAINTENANCE` (so no detached `gc --auto` or `maintenance run --auto` is still writing into the template when its snapshot is taken) and whatever `env` the caller passes to `copy_git_template()` (each distinct `env` gets its own template). Which test runs first therefore cannot change a template's commits or schema. A git build takes that environment as an explicit mapping (`build(root, env)`) and passes it to every subprocess as `env=`, never touching `os.environ`; after it, `assert_sane()` fails the build unless every repository has a resolvable `HEAD` (a bare one, a ref), run through the `subprocess.run` bound at import, so a test's mock cannot vouch for a template its mock built.
- A copy must not point back at the template: rewrite absolute paths in it (`copy_git_tree()` does for git config) and keep linked worktrees out of templates.

Measured for #1695 by paired runs of only the changed files on the base commit and on the branch (`-n 4`, alternated three times in one session on an otherwise idle machine, median of each file's summed JUnit time):

| File | Tests | Base (s) | Branch (s) | Change |
|------|------:|---------:|-----------:|-------:|
| `tests/test_settings_service.py` | 199 | 59.1 | 7.1 | -88% |
| `tests/test_sova_pr_git_phases.py` | 52 | 55.6 | 43.3 | -22% |
| `tests/test_db.py` | 223 | 47.7 | 23.0 | -52% |
| `tests/test_cli_run.py` | 49 | 46.0 | 17.2 | -63% |
| `tests/test_check_cache.py` | 79 | 42.8 | 33.0 | -23% |
| `tests/test_pr_checkout.py` (not changed) | 54 | 41.1 | 17.5 | -58% |
| `tests/test_no_double_dash.py` | 95 | 35.5 | 16.0 | -55% |
| `tests/test_model_profile.py` | 66 | 32.8 | 3.4 | -90% |
| `tests/test_settings_reset_api.py` | 28 | 20.9 | 4.4 | -79% |
| `tests/test_config.py` | 250 | 19.2 | 10.3 | -46% |
| `tests/test_review_threads.py` | 319 | 17.6 | 11.3 | -36% |
| `tests/test_writer_cancellation.py` | 26 | 17.5 | 2.7 | -84% |
| `tests/test_suitability_launch.py` | 143 | 16.2 | 2.9 | -82% |
| `tests/test_ntfy_notifications.py` | 192 | 14.5 | 11.4 | -22% |
| `tests/test_progression.py` | 356 | 13.1 | 5.9 | -55% |
| `tests/test_role_model_config.py` | 149 | 12.4 | 3.0 | -76% |
| `tests/test_pr_open_state.py` | 162 | 11.6 | 7.2 | -38% |
| `tests/test_assess_cli.py` | 20 | 11.4 | 2.2 | -80% |
| `tests/test_multi_project_scoping.py` | 32 | 9.3 | 4.3 | -54% |
| `tests/test_workflow_engine.py` | 157 | 8.3 | 6.6 | -20% |
| `tests/test_sync_assess_steps.py` (not changed) | 59 | 5.2 | 3.5 | -32% |
| `tests/test_retro.py` | 57 | 4.4 | 2.6 | -40% |
| `tests/test_worktree_deletion.py` | 5 | 3.0 | 0.8 | -74% |
| `tests/test_work_board_refresh.py` | 103 | 2.4 | 1.3 | -45% |
| `tests/test_review_convergence.py` | 46 | 2.4 | 0.9 | -63% |
| Total | 2921 | 549.7 | 241.9 | -56% (308 s) |

The 23 changed files save 283 s (503.7 s to 220.8 s), 20.7% of the full suite's 1,366 s summed baseline, against the 20% (about 275 s) issue #1695 set; each round on its own saved 281 to 284 s. `tests/test_pr_checkout.py` and `tests/test_sync_assess_steps.py` are in the total but are not files this branch changed: they benefit through `tests/process_fakes.py`, and bring the total to 308 s (22.5%). A run on a loaded machine inflates both sides and the saving with them, so a measurement taken while other test suites or agents run is not comparable with this table. What remains in the measured files is the work under test (a guard or gate script run, a check-cache key computed with git), not repeated setup.

`tests/test_dashboard_agents_modules.py` (531 tests, 42.5 s against 41.3 s) was measured and left as it is: its cost is one `node` process per dashboard script, which is the check itself, not repeated setup. So was `tests/test_silent_revert_guard.py` (64 tests, 30.3 s either way with per-test copies of the landed and reverted histories): it already starts from `invariant_repo` and `invariant_history`, and each test's time is its own guard run.

## Test Logging Configuration

`tests/conftest.py` configures structlog once per session (`configure_test_logging()`, applied by the autouse `_configure_test_logging` fixture) with production `setup_logging()`'s own processor chain plus `ConsoleRenderer(colors=False)`: `format_exc_info` flattens an `exc_info=True` log into a plain string, so the renderer never reaches structlog's default rich-with-locals traceback formatter (which is why passing an `exception_formatter` there would be dead config). Debug-level filtering is unchanged, so `structlog.testing.capture_logs()` still captures debug events exactly as before. Do not copy production's `cache_logger_on_first_use=True` into this chain: production configures once, while `configure_test_logging()` is re-applied whenever a test perturbs the process-global config, and caching freezes an already-used logger against the processor list it saw first. Both `capture_logs()` (which swaps the configured list in place) and the re-application then silently stop reaching that logger, and caching saves nothing at test scale (9 us per call measured either way). `logger_factory` is set explicitly to `structlog.PrintLoggerFactory(file=sys.stdout)`, bound fresh at call time, rather than left unset: production's own `setup_logging()` binds its factory to whichever `sys.stderr` object is live when it runs, and pytest's output capture closes that stream at the end of each test, so a test that calls production `setup_logging()` unpatched and then re-applies `configure_test_logging()` would otherwise inherit a factory pointing at a closed stream, raising `ValueError: I/O operation on closed file` on the next write. `stdout`, not `stderr`, to match the test suite's existing convention: `tests/test_jira_adapter.py::test_unmapped_status_logs_warning` already asserts a structlog warning lands on `capsys`'s `.out`, relying on structlog's unconfigured default (`PrintLoggerFactory()` with no `file`, which resolves to `stdout`). `tests/test_logging_rotation.py::TestTestLoggingConfiguration` guards the setting. Patch production `setup_logging()` (`sova/utils/logging.py`) out rather than calling it unpatched, as the dashboard and core test files do: it re-runs `structlog.configure()` with its own default filter level (INFO) and leaves it there for the rest of the process, silently dropping every later debug event. A test that must call it for real has to call `configure_test_logging()` again in teardown, as `test_logging_rotation.py` does; a session-scoped fixture cannot reinstate process-global state on its own.

Because this fixture binds structlog to `stdout`, an in-process test cannot observe the process's real unconfigured default, which `sova/utils/logging.py` points at `stderr`. A test that must prove a log line stays off the stdout a script reads (for example `TestConfigGet.test_get_keeps_a_skipped_setting_warning_off_stdout`) runs the CLI in a subprocess with `PYTHONPATH` set to the repository root and asserts on the captured `stdout` and `stderr` separately.

## Mock Patterns

### Patch at the import site, not the definition site

```python
# Correct: patch where it's imported
with patch("sova.adapters.github.run", new_callable=AsyncMock) as mock_run:

# Wrong: patching the definition module has no effect on the importer
with patch("sova.utils.shell.run", new_callable=AsyncMock):
```

Exception: when the code under test imports inside the function body (`from x import y` in the function), there is no module-level binding to patch, so patch the source module (`x.y`) and leave a one-line comment at the patch site explaining why.

`load_config`, `get_session` and `invalidate_config_cache` are bound at module scope in most `sova/` modules (#1213), so patching `sova.config.loader.load_config` or `sova.db.session.get_session` silently runs the real function. Two guards catch it. `tests/test_patch_targets.py` scans string-literal targets and pins each deliberate source patch per file and name, with the lazy reader that needs it. `tests/patch_target_guard.py` is an autouse runtime guard. It imports every `sova` module before the first test (`__main__` and the migration scripts excepted), so its coverage does not depend on which test imports a module first, wraps each module-scope binding of those three names, and fails a test, in teardown, when a wrapped binding runs while the source attribute is replaced (by a mock or any other object), which also catches a test that reaches the module through a `CliRunner`, the ASGI app or a fixture. For `load_config` it also fails a test when a binding runs for real while another module's binding is stubbed: one source patch used to cover every caller on a path, so a test that moved to `sova.<module>.load_config` must stub each module the path reaches (a CLI test stubs the root callback with the `no_cli_provider_init` fixture, since `sova.cli.app` loads the config of the working directory). After every fixture has torn down, a binding still holding a mock fails the test and is restored, so it cannot leak into later tests. A test that patches the source on purpose, because the reader imports lazily, carries `@pytest.mark.source_patch("<name>", "<reason>")`; one that stubs a single module's `load_config` and wants the real config elsewhere carries `@pytest.mark.partial_patch("load_config", "<reason>")`.

### ShellResult helpers

A file that builds several results keeps one factory (move it to a helper module once a second file needs it):

```python
def _shell_result(stdout="", stderr="", returncode=0):
    return ShellResult(returncode=returncode, stdout=stdout, stderr=stderr)
```

### Multi-call methods with `side_effect`

```python
mock_run.side_effect = [
    _shell_result(stdout='{"labels": []}'),  # first call
    _shell_result(),  # second call
]
```

### Context factory: `_make_ctx`

Import it from `tests/core_helpers.py`; define a local one only when a file needs other defaults.

Take `tmp_path` as the first parameter rather than defaulting `project_dir` to a
literal `/tmp/...` path: a shared literal collides across parallel test workers
and across runs, where `tmp_path` is unique per test. Callers pass their own
`tmp_path` fixture through.

```python
def _make_ctx(tmp_path: Path, **kwargs) -> ExecutionContext:
    defaults = {
        "project_dir": tmp_path,
        "config": ProjectConfig(),
        "adapter": _mock_adapter(),
        "issue_number": "42",
        "role": "developer",
    }
    defaults.update(kwargs)
    return ExecutionContext(**defaults)


def test_something(tmp_path: Path) -> None:
    ctx = _make_ctx(tmp_path, issue_number="7")
    ...
```

### `patch.object` for split modules

Patch the module that looks the name up, not the one that defines it. `sova/runs/lifecycle.py` imports `_create_task_run` from `sova/runs/db.py`, so `start_agent()` reads it from its own module:

```python
# Correct: the name start_agent() looks up
patch.object(agent_lifecycle, "_create_task_run", new_callable=AsyncMock, return_value=5)

# Wrong: patches the defining module, which start_agent() never reads
patch.object(agent_db, "_create_task_run", new_callable=AsyncMock, return_value=5)
```

## Dashboard / FastAPI Testing

Build the client on the shared `dashboard_app` fixture rather than calling `create_app()` per test:

```python
@pytest.fixture
async def client(dashboard_app):
    async with AsyncClient(transport=ASGITransport(app=dashboard_app), base_url="http://test") as ac:
        ac.headers.update(csrf_request_headers(ac))  # only if the tests post to guarded routes
        yield ac
```

`tests/conftest.py` builds one `create_app(multi_project=False)` per test module (`_module_dashboard_app`), under the same cwd, home, env and keyring isolation the autouse fixtures give a test, and `dashboard_app` resets it around every test: it clears `dependency_overrides`, restores `app.state` to its built value, empties the rate limiter's counters, and points `sova.runs.pool` and `sova.runs.handoff_store` at the test's working directory, as `create_app()` did. Building the app mounts every router and a Jinja environment that compiles each template on first render, which the shared app does once per module instead of once per test. `tests/test_dashboard_app_fixture.py` proves an override set in one test is gone in the next.

Call `create_app()` yourself only when the test needs an app built differently: an env var or config value read at build time (`SOVA_DASHBOARD_RATE_LIMIT_PER_MINUTE`, host, port), an explicit `project_dir`, or multi-project mode. Do not mutate the shared app in a way the reset does not undo (adding routes or middleware).

### Dialog and focus code under node

There is no browser or jsdom in the suite. Test dialog, panel and focus code by running the real `static/js/` modules under node, in a `vm` context whose `document` is the fake DOM of `tests/fixtures/fake_dom.cjs`, as `tests/test_dashboard_modal.py` and `tests/test_dashboard_feed_panel.py` do. The fake DOM models focus and rendering, and throws on anything it does not model. A hand-made stub node does not replace it: with `contains: () => false` the code that restores focus after a redraw never runs, so the test passes without it.

The fake DOM has no cascade and no transition timing, so it cannot see a `focus()` that the browser ignores because CSS still hides the element on its first frame. Assert such a rule from `style.css` in a test of its own (`test_visibility_switches_at_once_on_open_and_after_the_fade_on_close`) and check the behavior once in Chrome.

### Dashboard design drift guard

`tests/test_dashboard_design_drift_guard.py` counts five hand-rolled patterns (native `title=`, `text-[9px]` to `text-[11px]`, raw stat cards, hex literals, `fixed inset-0` shells) per file in `templates/` and `static/` against a `BASELINE` dictionary. A file over its baseline fails with line numbers; a file under it fails too, so a migration PR lowers the baseline in the same change and the freed headroom cannot be reused. A pair in `ALLOWLIST` (with a reason) is exempt outright, and a block in `EXEMPT_BLOCKS` (the `SOVA_COLORS` fallback table in `static/js/core/colors.js`) is blanked for one pattern so a hex literal anywhere else in that file still counts. Jinja tags are blanked for `title=` only, so a violation written inside a tag is still counted. After a deliberate scanner change, re-seed with `python3 -m tests.test_dashboard_design_drift_guard`. `tests/test_dashboard_component_vocabulary.py` keeps the `_components.html` macros (`stat_card`, `btn`, `badge`, `empty_state`), their `static/js/core/components.js` twins (`statCardHtml`, `sovaBtn`, `badgeHtml`, `emptyStateHtml`) and the `sovaColor()` fallback table in step with `style.css`, checks that the badge color tokens equal the ones `sova/work/state.py` emits, that every `sovaColor('name')` caller names a real token, and that every class the helpers emit is in `style.css` or `tailwind.min.css`.

### File-backed service isolation

Services with mtime caches (`sova.runs.handoff_store`) need monkeypatching:

```python
monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
handoff_store._handoff_caches.clear()
```

A dashboard route names its project through `ActiveProject`. On a single-project server it reads the request
contextvar and then the agent pool's startup project; on a hub only the contextvar counts (the startup project never
applies, so a test that patches `agent_pool._default_project_dir` on a hub-built app gets a 404). Point a route at a
test project with `patch("sova.config.context.get_project_dir", return_value=tmp_path)` (the hub's per-request
project) or `monkeypatch.setattr(agent_pool, "_default_project_dir", tmp_path)` (a single-project app's startup
project), never by patching a name inside one router module.

## CLI Testing

```python
from typer.testing import CliRunner

runner = CliRunner()

result = runner.invoke(app, ["status"])
assert result.exit_code == 0
```

## Bash / Invariant Testing

Each invariant script must:
1. Pass `shellcheck` (enforced by `make lint-bash`)
2. Handle `--help` gracefully (`make test-bash` exits 1 when one does not, and `tests/test_bash_scripts.py` runs it for every script)
3. Exit 1 when a diff against `origin/<base>` cannot be read, never pass unchecked (#1679; `tests/test_bash_scripts.py`)

A script's own logic is tested in pytest against throwaway repositories; a scan of this repository's whole tree is not. `invariants/no-double-dash.sh --all`, `invariants/file-encoding.sh --all`, `invariants/logger-name.sh --all` and `invariants/function-complexity.sh --all` run in `make lint-tree`, which `make lint` and CI's Static Checks job both run (#1191 moved the first two there, when inside pytest they cost 33 s of a local run). `invariants/structured-logging.sh` has no `--all` mode, so `tests/test_structured_logging.py` keeps its whole-tree test.

Real-git tests are dominated by process starts, which a Mac runs several times slower than a CI runner, so build each history once and copy it:

- Every repository a shared helper builds (`InvariantRepo`, `init_git_project()`, `init_pr_repo()`) sets `gc.auto=0` and `maintenance.auto=false` in its own config, and their git calls pass the same settings through `NO_BACKGROUND_MAINTENANCE` (`tests/process_fakes.py`): background maintenance otherwise forks a process that holds `maintenance.lock` while `copy_to()` copies the repository or pytest removes it (#1680).
- `copy_git_template(build, dest, env=None)` (`tests/process_fakes.py`) is the same pattern for any other repository: `build(root, env)` runs once per xdist worker (and per distinct `env`), in that worker's `tmp_path_factory` directory, under the fixed build environment described in "Shared Test State", and each call copies the tree to `dest`, rewrites every absolute path to the template in each copied `config` (a remote URL) and refreshes the copied index. `init_git_project()`, `init_pr_repo()`, the `Fixture` in `tests/test_sova_pr_git_phases.py`, `_init_repo()` in `tests/test_check_cache.py` and `_init_repo()` in `tests/test_no_double_dash.py` use it. A template must hold no linked worktree (its metadata points back at the template), so a test adds its worktrees to its own copy. The `_git_templates_dir` session fixture in `tests/conftest.py` fails the session if a test wrote into a template.
- `invariant_repo` is a copy of a session-scoped template (`InvariantRepo.copy_to()` copies the bare `origin` and the clone, and relinks the clone's `origin` URL), not a fresh `git init` per test.
- `invariant_history(dest, build, *args)` (module scope) runs `build(repo, *args)` once per module for each distinct `(build, args)` and returns a copy at `dest`, so parametrized cases that start from the same commits share one history (`tests/test_squash_file_set_check.py`, the `seeded` fixture in `tests/test_silent_revert_guard.py`). `build`'s return value is discarded: read a commit back from a ref.
- A read-only check that must behave the same in several shells runs each shell against one repository and compares the results, instead of parametrizing a test that rebuilds the history per shell (`Repo.run_check()` in `tests/test_integrate_pr_dropped_file_check.py`).
- A fake CLI that a polled bash block calls many times is a bash function, not a script: `tests/ci_wait_fakes.py` writes `gh` and `sleep` functions to a file the block's `bash -c` sources through `BASH_ENV`, keeps a failing `gh` on `PATH` behind them, and the tests cut the block's 16-poll budget to `TEST_POLL_BUDGET` with `shorten_poll_budget()`.

## Parametrized Tests

```python
@pytest.mark.parametrize(
    "model_cls, field, invalid_value",
    [
        (AgentConfig, "max_budget", Decimal("-1")),
        (AgentConfig, "step_timeout", 0),
    ],
)
def test_rejects_invalid_values(model_cls, field, invalid_value):
    with pytest.raises(ValueError):
        model_cls(**{field: invalid_value})
```

Give each case a `pytest.param(..., id="...")` when the values alone do not say what the case is, so a failure names the scenario, and keep the reason a case exists (a regression, a review finding) as a comment above it.

## Before Adding a Test

Test code grew by about 1.7 lines per product line from May 2026, and by 2.7 in early November (#1383). The `testing-patterns` skill carries all seven rules below, and the `develop` command (Step 2 and its self-check) the first six; `/review` and `/review-pr` check the second, fourth and fifth, `debug` carries the second, and the distributed `testing.md` guideline sums up the first, second, fourth and fifth in three lines. A Claude Code pipeline step starts without skills (`tool_turn_start()` in `sova/llm/cli_args.py`), so the `develop` command is the copy a pipeline develop agent reads; the seventh reaches a pipeline agent through the coverage prompts (`coverage_test_rules()`, below):

- **One test per behavior**: list the scenarios the change must handle (success, failure, edge case) before writing a test; each gets one test, or one case of a parametrized test, and only when no existing test already proves it
- **Extend before adding**: scenarios that share a set-up, several failures of the same call (a case per failure, not a function per `except` branch) and a test that differs only in its values from an existing test, or from another one written in the same change, are cases of one parametrized test (parametrize the existing one if it is not yet), never a function each
- **Removed behavior takes its tests with it**: a change that removes or replaces behavior deletes the old tests, or turns them into the tests of the new behavior, in the same change and in the first `develop` call: the check-fix loop that follows treats a deleted test file, or an edit to a test file the step had not touched, as weakening and restores it (`develop.guard_test_weakening`). No test is deleted only to make a failing check pass. The agent lists what it deleted as `Deleted tests:` at the start of `## Test Failure Evidence` (the section is cut after 12,000 characters), which reaches the PR body
- **No mock-call-only tests**: a test whose only assertion is that a mock was called proves the wiring, not the behavior: assert the result. When the call is the contract (a write, a send, a spawn the code exists to produce), assert what it was called with (`assert_called_once_with`), so the test fails when the code skips the side effect
- **No phrase tests on prose**: do not assert that a sentence exists in documentation or other prose unless another component parses that phrase (a heading `compute_quality_score()` scores, a marker a workflow matches on); do not assert only that an attribute or import exists
- **Imports at the top of the file**: a new test imports at the top of its file; import inside a test only when the import must happen there (it has to follow a `monkeypatch`, or the import itself is under test), and say why in a comment. Moving the in-body imports of existing tests is not a scout fix
- **A coverage gate is met with cases**: SonarCloud requires 80% of a PR's new lines covered (`external_reviews.sonarcloud.coverage_threshold`) and `make check` 94% of the whole tree. A change below a gate gets cases on the tests that already set up the uncovered path; a function every other test mocks gets direct tests of its behavior, not one per branch, and the failures of one call are one parametrized test. Each case asserts the result, never only that a line ran

Reviews apply these rules from both sides (the shared review's checklist, the panel's `test_coverage` focus, `/review` and `/review-pr`): a missing test is a finding only when the reviewer can name the input and the result that no test checks, and copies of one test with other values, mock-call-only tests and phrase checks on prose are findings too, which `/review` reports only for a diff whose added test lines far exceed its added production lines (`docs/architecture-deep-dive.md`, "The reviewer's rule on tests is two-sided").

A fix round carries **Extend before adding** as well: the fix prompts (the address-review step, the new-code check, the external-findings and coverage prompts) state it as `EXTEND_EXISTING_TEST` (`sova/utils/prompt_rules.py`), and `/address-pr` step 7 words it for the command.

An uncovered line alone is not a reason for a test: a figure below a gate is. In a SOVA run `check_new_code` measures the share of new lines covered before the first push, and after CI SOVA asks for tests only when SonarCloud reports a `new_coverage` figure below `external_reviews.sonarcloud.coverage_threshold`: no figure (a PR with nothing to cover) or an unreadable one is unknown, never 0%. Both prompts carry `coverage_test_rules()` (`sova/adapters/external_reviews.py`): stop once the gate is met, add cases to the test that already sets up the path, and leave a line nobody would notice failing uncovered when the gate is met without it. Neither prompt knows the whole-tree floor (94% here), which `make check` and CI still enforce.

## Redundancy Report

`make test-redundancy` runs the suite once with per-test branch coverage and writes `build/test-redundancy/report.md`: per test file, the tests whose coverage other tests of the same file repeat (`scripts/redundant_tests.py`, #1816). It is slow and uses every core, so run it by hand on an otherwise idle machine. `make check`, CI and agents never run it.

```bash
make test-redundancy                                                     # the whole suite
make test-redundancy REDUNDANCY_TESTS="tests/test_x.py tests/test_y.py"  # only some test files
make test-redundancy REDUNDANCY_DIR=build/test-redundancy-after          # keep the earlier run: the same directory is overwritten
python3 scripts/redundant_tests.py build/test-redundancy                 # write the report again from the recorded run
```

Writing the report again works only while the test files are unchanged since the run started: after an edit, record the run again.

The report opens with a table of the test files, the most candidate lines first, then lists each file's candidates.

| Column | Meaning |
|--------|---------|
| Functions | Test functions. All cases of a parametrized test count as one, as does a method that several classes of the file inherit, since the function is what can be deleted |
| Not judged | Functions whose body ran no line under `sova/` (a test of a shell script, a stylesheet, JavaScript, or code run in a subprocess), and those with a case that failed or was skipped. A test file that was skipped whole or failed to import counts as one. The report says nothing about them |
| Redundant | Functions whose every line and jump between lines, setup and teardown included, another function of the file also ran. Each could go alone |
| Candidates | The redundant functions that could all go together without losing coverage. Of two tests that cover the same code, only the longer is one |
| Candidate lines | Source lines the candidates take up, decorators included |
| Covered by | The one remaining test that covers all of the candidate, or "several tests" |
| Seconds | Setup, call and teardown time under the slower tracer: compare files with it, not with a normal run |

**A candidate is a question, not a verdict.** Coverage records what a test ran, not what it asserted. When this was written (December 2026), 7 of the 12 functions in `tests/test_utils_retry.py` were candidates, and each states a different rule of the same few lines (a permanent error stops at once, the last exception propagates unchanged). Read the candidate next to the test in "Covered by":

- **Delete it** when the other test asserts the same behaviour.
- **Fold the two into one parametrized test** when they differ only in inputs and expected result.
- **Keep it** when it states a behaviour of its own: an error path, a regression its docstring names, a contract check, a different part of the same rendered page.

The report errs toward keeping a test. An exception's jump counts as coverage of its own, and whatever runs once is credited to the test that ran it first: the modules a worker process imports late, a module-scoped or session-scoped fixture, a cached value. It compares within one file only: a test repeated by another file is not listed. After removing tests, run it again into another directory; the remaining tests are judged afresh.

A line starting "Incomplete" means that a test crashed its worker process, which lost the coverage of every test that worker had already run. Fix that test or leave its file out, and record again before acting on the report.

## Common Pitfalls

1. **Missing cache clears**: file-backed services cache by mtime. Clear `_handoff_caches` in tests.
2. **Async context managers**: always `async with await get_session() as session:`.
3. **DB fixture scope**: request the shared `reset_db_rows` fixture (per-test row reset over one session-scoped engine per xdist worker); see "In-Memory Database Fixture" above. Do not add a `scope="module"` DB fixture: module scope gives neither per-test isolation nor the shared engine's speed, and an engine built in one module's scope is still live when the next module runs.
3a. **Module-level caches and lock dicts**: a PR that adds one to `sova/` also adds an autouse fixture that `.clear()`s it before and after each test. An `asyncio.Lock` is bound to the event loop that first used it.
3b. **A regression test must fail with the fix reverted**: revert the fix locally and confirm the test fails before trusting it. A concurrency test whose mocks never suspend (no `await asyncio.sleep(0)` or `asyncio.Event` barrier) runs sequentially and proves nothing.
3c. **Seeding fixture ordering**: `reset_db_rows` is requested via `pytest.mark.usefixtures`, not `autouse=True`, so pytest resolves it *after* any autouse fixture in the same module or class. A file-specific fixture that inserts rows and is itself written as `@pytest.fixture(autouse=True)` therefore runs first and has its rows silently deleted before the test body sees them, no error, no failure, just a test that passes vacuously. Take `reset_db_rows` as an explicit parameter on that seeding fixture, even when it is autouse (`async def seed_rows(reset_db_rows): ...`), to force the correct order.
4. **No per-file-only helpers in conftest.py**: a helper only one file uses stays in that file; one several files need lives in a helper module under `tests/` (`core_helpers.py` holds `_make_ctx`) and is imported, never copied (see "Test File Layout"). `tests/conftest.py` is reserved for autouse isolation fixtures and helpers genuinely shared across multiple test modules.
5. **Ambient `SOVA_*` env vars**: a dev shell running SOVA agents may export `SOVA_MCP_TOKEN`, `SOVA_AGENT_RUN`, etc. `tests/conftest.py`'s autouse `_isolate_sova_env` fixture strips all `SOVA_*` vars except `SOVA_DATABASE_URL` before each test so Pydantic Settings config construction is deterministic. If a test needs a specific `SOVA_*` var, set it explicitly via `monkeypatch.setenv` inside the test.
6. **Never write to a hard-coded `/tmp/...` path**: use the `tmp_path`/`tmp_path_factory` fixtures. A fixed path is a real, shared location on disk that collides across `pytest-xdist` workers and survives between runs. `tests/conftest.py`'s autouse `_isolate_cwd` fixture already chdirs each test into a fresh temp directory (so `load_config(None)`'s `Path.cwd()` fallback can't read the developer's real `.claude/sova.db`), and the sibling autouse `_isolate_home_config` fixture monkeypatches `Path.home()` (plus `sova.config.registry._REGISTRY_DIR`/`_REGISTRY_FILE` directly, since those module constants are bound to the real `Path.home()` at import time) to a fresh temp directory, so `sova/db/session.py:_get_database_url()`'s no-project-dir fallback and the project registry can never resolve under the developer's real `~/.config/sova/`. These two fixtures cover the ambient fallback paths; they do not protect an explicit `Path("/tmp/...")` literal passed as `project_dir` or similar, which must be replaced with `tmp_path` at each call site. `tests/conftest.py`'s `pytest_sessionstart`/`pytest_sessionfinish` hooks record and compare the mtime of three specific paths known to have been hardcoded this way historically (`/tmp/test`, `/tmp/test-project`, `/tmp/worktree`), plus the mtime of every path beneath each of them, and fail the session if any of those changed, appeared, or disappeared, catching a future literal reintroduced on a path a mocked collaborator happens to share (#1209). The descendants matter as much as the roots: writing `/tmp/test/existing.txt` inside a pre-existing `/tmp/test` directory leaves that directory's own mtime untouched, so a root-only snapshot would miss it.
7. **Warnings are promoted to errors**: `pyproject.toml`'s `filterwarnings = ["error", ...]` turns any warning not explicitly allowlisted there into a test failure, so a new warning is caught immediately instead of scrolling by unnoticed. Each allowlist entry is scoped as narrowly as the warning category (and, where practical, message) allows; fix the underlying cause (e.g. an `AsyncMock` coroutine a test's own early-return path never awaits) rather than widening an entry, and never allowlist `PytestUnraisableExceptionWarning` as a shortcut around a task whose exception is genuinely never retrieved. The only "coroutine was never awaited" entry covers `AsyncMock`'s own coroutine, so any other unawaited coroutine fails the suite: a mocked `asyncio.run`, `asyncio.wait_for` or `asyncio.create_task` must close the coroutine it is handed, which `side_effect=closing_stand_in(result)` or `closing_stand_in(raises=TimeoutError)` (from `tests/conftest.py`) does. pytest reports a leaked coroutine on whichever test the garbage collector next runs during, so bisect from the test before the one that failed.
8. **Mock a sync function with `MagicMock`, never `AsyncMock`**: calling an `AsyncMock` returns a coroutine instead of running its `side_effect`, so an `AsyncMock(side_effect=ValueError(...))` patched onto a sync function such as `load_config` never raises there. The code under test fails later on the coroutine instead, and a "this error stays opaque" test passes without exercising the error it names (PR #1298; earlier, never-awaited warnings in PR #345). Add `mock.assert_called_once()` to an error-path test so a mock that never fired fails it.
9. **One condition per `assert`**: never `assert a and b` (or `assert x is not None and x.attr == v`). SonarCloud S9073 reports every composite assertion as a new issue, and a failure cannot say which half failed. Split it into one assertion per condition, each with its own message (PR #1282, PR #1478).
10. **Every test starts with no default project**: `create_app()` and `set_project_dir()` set one process-wide, and `pytest_runtest_protocol` in `tests/conftest.py` undoes it after each test (`restored_default_project()`: the agent pool's and the handoff store's default, and the pool mapping). That includes what a module-, class- or session-scoped fixture set while the first test to use it was starting: later tests get the cached app but no default, so set both again in a function-scoped fixture (`agent_pool.set_project_dir(...)`, `handoff_store.set_project_dir(...)`), as `dashboard_app` does over `_module_dashboard_app`. A test whose result depends on the default states it, usually with `patch("sova.runs.pool.get_default_project_dir", return_value=...)`. A fixture that reads `sova.settings.store.default_values()` also clears its process-wide cache (`_default_values.cache_clear()`) before and after (PR #1478).
11. **Find the cause of a red test before blaming a commit**: run it alone, in the full suite and on an older commit. A result that differs between those runs depends on state an earlier test left, so print that state, and a mock's `await_args_list`, in both runs before suspecting the product. A failed async test can leave an `asyncio.Lock` locked and bound to a dead loop, which shows up as many `bound to a different event loop` errors in unrelated files (PR #1687, PR #1775, PR #1834).
12. **Give each pytest run started in parallel its own `--basetemp`**: runs that share one clean up each other's temp directories, and a run whose tests all passed can then exit non-zero.
13. **Prove that tests catch a fault by breaking a copy, never the worktree**: make one directory per broken guard with the code and its tests, run them in parallel, and include an unmodified copy that must pass. A guard whose broken copy stays green is untested. When every fault is caught, only the code already written is covered: PR #1833 caught 20 of 20 and PR #1861 18 of 18, and review still found cases nobody had written.
14. **Patch `load_config` with a real `ProjectConfig()`, never a bare `MagicMock()`**: every setting read off a mock is truthy, which hides the type errors the test exists to catch.
15. **Key a mock's `side_effect` on its arguments**: one payload for every call lets the wrong code path satisfy the assertion.
16. **Assert the outcome, not elapsed time or a call count, when a mocked timeout is under a second**: such a margin flakes under xdist.
17. **A subprocess that overrides `HOME` also passes `PYTHONUSERBASE`** (`site.getuserbase()`): user site-packages live under `HOME`, so a `pip install --user` environment otherwise fails with `ModuleNotFoundError`.
18. **Reproduce a leaked database connection serially, with warnings as errors**: `pytest <file> -p no:randomly -n 0 -W error::ResourceWarning -W error::pytest.PytestUnraisableExceptionWarning`. Garbage collection blames a later test, so suspect the one that ran just before it.
19. **Run a change to the warning filters on CI's oldest Python too**: the texts differ between 3.12 and 3.14 and between library versions, so an allowlist entry that works locally can miss on CI.
20. **Never commit in a worktree while its suite runs**: a HEAD that moves mid-run makes the start paths answer `restart_required`, and about 100 tests fail with no defect behind them.
