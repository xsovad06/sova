"""Tests for .github/scripts/rerun-failed-tests.sh, which runs `make test-ci` on a push to main (#1738).

Each case builds a small project with its own Makefile and runs real pytest in it, because what matters is how
pytest, xdist, pytest-cov and make report a failure, not how a stub says they do.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not shutil.which("jq") or not shutil.which("make"), reason="jq or make not installed")

SCRIPT = Path(__file__).parent.parent / ".github" / "scripts" / "rerun-failed-tests.sh"

MAKEFILE = """\
TEST_CI_COVERAGE = --cov=pkg --cov-report=xml --cov-report=term --cov-fail-under=94
test-ci: ## A comment, as in the real target
\tCOVERAGE_CORE=sysmon pytest tests/ -n 2 -q $(TEST_CI_COVERAGE) --timeout=30
"""
PYPROJECT = """\
[tool.pytest.ini_options]
asyncio_default_fixture_loop_scope = "function"
filterwarnings = ["error"]
"""
# True the first time a name is asked for, so a test can fail once and then pass.
HELPER = """\
from pathlib import Path


def first_time(name):
    seen = Path(f"seen-{name}")
    if seen.exists():
        return False
    seen.touch()
    return True
"""
COVERED = "def used():\n    return 1\n"
UNCOVERED = COVERED + "".join(f"\n\ndef unused_{i}():\n    return {i}\n" for i in range(5))
# 15 of 16 statements run, 93.75%: under the floor of 94, but 94 once rounded to a whole number.
JUST_UNDER = COVERED + "".join(f"X{i} = {i}\n" for i in range(12)) + "\n\ndef unused():\n    return 0\n"
STEADY = "from pkg import used\n\n\ndef test_steady():\n    assert used() == 1\n"
FLAKY = """\
import pytest
from helper import first_time


@pytest.mark.parametrize("case", {cases!r})
def test_flaky(case):
    assert not first_time(case)
"""
ALWAYS_FAILS = "def test_broken():\n    assert False\n"
SKIPS_THE_SECOND_TIME = """\
import pytest
from helper import first_time


def test_skips():
    if not first_time("skip"):
        pytest.skip("not this time")
    assert False
"""
IMPORT_FAILS_ONCE = """\
from helper import first_time

if first_time("import"):
    raise ImportError("only the first import fails")


def test_never_ran_in_the_first_pass():
    pass
"""
THREAD_RAISES = """\
import threading


def test_thread():
    thread = threading.Thread(target=lambda: 1 / 0)
    thread.start()
    thread.join()
"""
CONTROLLER_CRASHES_ON_A_FAILURE = """\
import os


def pytest_runtest_logreport(report):
    if report.failed and "PYTEST_XDIST_WORKER" not in os.environ:
        raise RuntimeError("controller crashed")
"""


REPORTS_A_SESSION_PROBLEM = """\
def pytest_sessionfinish(session):
    if not hasattr(session.config, "workerinput"):
        session.config.cache.set("sova/session_problems", ["a shared path changed"])
"""


@dataclass
class Outcome:
    returncode: int
    output: str
    flaky_ids: list[str] | None
    step_output: str
    summary: str


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "tests").mkdir(parents=True)
    (root / "pkg").mkdir()
    (root / "Makefile").write_text(MAKEFILE, encoding="utf-8")
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (root / "helper.py").write_text(HELPER, encoding="utf-8")
    (root / "pkg" / "__init__.py").write_text(COVERED, encoding="utf-8")
    (root / "tests" / "test_steady.py").write_text(STEADY, encoding="utf-8")
    return root


def _add_test(project: Path, name: str, source: str) -> None:
    (project / "tests" / f"test_{name}.py").write_text(source, encoding="utf-8")


def _run(project: Path, *overrides: str) -> Outcome:
    """Run the script in *project* the way the CI step does, with this interpreter's pytest and coverage on PATH."""
    runner = project.parent / "runner"
    bin_dir = project.parent / "bin"
    for directory in (runner, bin_dir):
        directory.mkdir()
    for tool, args in {"pytest": "-m pytest", "coverage": "-m coverage", "python3": ""}.items():
        shim = bin_dir / tool
        shim.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" {args} "$@"\n', encoding="utf-8")
        shim.chmod(0o755)
    # This suite may itself run under `make test-ci`, xdist and coverage: none of that may reach the inner run.
    inherited = ("PYTEST_", "COV_", "COVERAGE_", "TEST_CI_", "MAKE", "MFLAGS", "SOVA_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(inherited)}
    env |= {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "COLUMNS": "300",  # pytest cuts its summary lines at the terminal width
        "RUNNER_TEMP": str(runner),
        "GITHUB_OUTPUT": str(runner / "output"),
        "GITHUB_STEP_SUMMARY": str(runner / "summary"),
    }
    for name in ("output", "summary"):
        (runner / name).touch()
    result = subprocess.run(
        ["bash", str(SCRIPT), *overrides], cwd=project, env=env, capture_output=True, text=True, check=False
    )
    flaky = runner / "flaky-tests.txt"
    return Outcome(
        returncode=result.returncode,
        output=result.stdout + result.stderr,
        flaky_ids=flaky.read_text(encoding="utf-8").splitlines() if flaky.exists() else None,
        step_output=(runner / "output").read_text(encoding="utf-8"),
        summary=(runner / "summary").read_text(encoding="utf-8"),
    )


def _assert_not_called_flaky(outcome: Outcome) -> None:
    assert outcome.returncode != 0, outcome.output
    assert outcome.flaky_ids is None
    assert outcome.step_output == ""
    assert outcome.summary == ""
    assert "::warning" not in outcome.output


def test_a_green_first_pass_is_not_re_run(project: Path) -> None:
    outcome = _run(project)
    assert outcome.returncode == 0, outcome.output
    assert outcome.flaky_ids is None
    assert outcome.step_output == ""


@pytest.mark.parametrize("cases", [["50% a::b"], ["a", "b", "c", "d", "e"]], ids=["one-odd-id", "the-most-allowed"])
def test_tests_that_pass_the_second_time_are_reported_as_flaky(project: Path, cases: list[str]) -> None:
    _add_test(project, "flaky", FLAKY.format(cases=cases))
    outcome = _run(project)
    ids = [f"tests/test_flaky.py::test_flaky[{case}]" for case in cases]

    assert outcome.returncode == 0, outcome.output
    assert outcome.flaky_ids is not None
    assert sorted(outcome.flaky_ids) == ids
    assert outcome.step_output == "flaky=true\n"
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    warnings = [line for line in outcome.output.splitlines() if line.startswith("::warning")]
    assert len(warnings) == len(ids)
    for test_id in ids:
        # GitHub decodes %25 back to a percent sign, and would drop or misread a bare one.
        assert any(test_id.replace("%", "%25") in line and version in line for line in warnings)
        assert test_id in outcome.summary


def test_the_coverage_report_stays_the_first_pass(project: Path) -> None:
    # The flaky test never imports pkg, so a report written by the re-run would show pkg uncovered.
    _add_test(project, "flaky", FLAKY.format(cases=["a"]))
    outcome = _run(project)
    assert outcome.returncode == 0, outcome.output
    assert 'line-rate="1"' in (project / "coverage.xml").read_text(encoding="utf-8")


def test_the_leg_without_coverage_recovers_too(project: Path) -> None:
    (project / "pkg" / "__init__.py").write_text(UNCOVERED, encoding="utf-8")
    _add_test(project, "flaky", FLAKY.format(cases=["a"]))
    outcome = _run(project, "TEST_CI_COVERAGE=")
    assert outcome.returncode == 0, outcome.output
    assert outcome.flaky_ids == ["tests/test_flaky.py::test_flaky[a]"]
    assert not (project / "coverage.xml").exists()


@pytest.mark.parametrize(
    ("tests", "reason"),
    [
        ({"broken": ALWAYS_FAILS}, "did not pass the re-run"),
        ({"broken": ALWAYS_FAILS, "flaky": FLAKY.format(cases=["a"])}, "did not pass the re-run"),
        ({"skips": SKIPS_THE_SECOND_TIME}, "did not pass the re-run"),
        ({"flaky": FLAKY.format(cases=list("abcdef"))}, "6 tests failed"),
        ({"import": IMPORT_FAILS_ONCE, "flaky": FLAKY.format(cases=["a"])}, "could not be collected"),
    ],
    ids=["fails-twice", "one-of-two-fails-twice", "skipped-on-the-re-run", "too-many", "collection-error"],
)
def test_a_failure_the_re_run_cannot_clear_fails_the_job(project: Path, tests: dict[str, str], reason: str) -> None:
    for name, source in tests.items():
        _add_test(project, name, source)
    outcome = _run(project)
    _assert_not_called_flaky(outcome)
    assert reason in outcome.output


def test_a_total_that_only_rounds_up_to_the_floor_fails_the_job(project: Path) -> None:
    (project / "pkg" / "__init__.py").write_text(JUST_UNDER, encoding="utf-8")
    _add_test(project, "flaky", FLAKY.format(cases=["a"]))
    outcome = _run(project)
    _assert_not_called_flaky(outcome)
    assert "under the coverage floor" in outcome.output


@pytest.mark.parametrize("with_flaky_test", [False, True])
def test_a_first_pass_under_the_coverage_floor_fails_the_job(project: Path, with_flaky_test: bool) -> None:
    (project / "pkg" / "__init__.py").write_text(UNCOVERED, encoding="utf-8")
    if with_flaky_test:
        _add_test(project, "flaky", FLAKY.format(cases=["a"]))
    outcome = _run(project)
    _assert_not_called_flaky(outcome)
    assert ("under the coverage floor" if with_flaky_test else "names no failed test") in outcome.output


def test_a_run_pytest_did_not_finish_is_not_re_run(project: Path) -> None:
    # The cache names one failed test here, but the rest of the suite never reported.
    (project / "conftest.py").write_text(CONTROLLER_CRASHES_ON_A_FAILURE, encoding="utf-8")
    _add_test(project, "flaky", FLAKY.format(cases=["a"]))
    outcome = _run(project)
    _assert_not_called_flaky(outcome)
    assert "pytest exited 3" in outcome.output


def test_a_session_problem_is_not_cleared_by_a_re_run(project: Path) -> None:
    (project / "conftest.py").write_text(REPORTS_A_SESSION_PROBLEM, encoding="utf-8")
    _add_test(project, "flaky", FLAKY.format(cases=["a"]))
    outcome = _run(project)
    _assert_not_called_flaky(outcome)
    assert "outside any test" in outcome.output


def test_the_re_run_keeps_the_warning_filters(project: Path) -> None:
    _add_test(project, "thread", THREAD_RAISES)
    outcome = _run(project)
    _assert_not_called_flaky(outcome)
    failed = [line for line in outcome.output.splitlines() if line.startswith("FAILED tests/test_thread.py")]
    assert len(failed) == 2, outcome.output
    assert all("PytestUnhandledThreadExceptionWarning" in line for line in failed)
