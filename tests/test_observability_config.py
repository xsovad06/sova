"""Tests for the baseline observability layer (issue #638).

These guard the structural contract of the CI/hook wiring for coverage
reporting and secrets scanning. They assert on raw file text (no YAML or
gitleaks dependency) so they run under the plain dev extras.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parent.parent

CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
SONAR_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "sonarcloud.yml"
PRE_PUSH_HOOK = REPO_ROOT / ".githooks" / "pre-push"
GITLEAKS_CONFIG = REPO_ROOT / ".gitleaks.toml"
MAKEFILE = REPO_ROOT / "Makefile"


@pytest.fixture(scope="module")
def ci_text() -> str:
    return CI_WORKFLOW.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def makefile_text() -> str:
    return MAKEFILE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def sonar_text() -> str:
    return SONAR_WORKFLOW.read_text(encoding="utf-8")


def _job_block(ci_text: str, job_id: str) -> str:
    pattern = rf"^  {job_id}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\s*$|\Z)"
    match = re.search(pattern, ci_text, re.DOTALL | re.MULTILINE)
    assert match is not None, f"{job_id} job not found in ci.yml"
    return match.group(1)


@pytest.fixture(scope="module")
def hook_text() -> str:
    return PRE_PUSH_HOOK.read_text(encoding="utf-8")


def _test_ci_recipe(makefile_text: str) -> str:
    """Return the `test-ci` target's recipe (target line plus its tab-indented body).

    Every flag assertion below is scoped to this recipe rather than to the whole
    Makefile: `--cov=sova` or `--timeout=60` appearing in some other target
    (`test-all`, `test-runtime`) must not satisfy a claim about what CI runs.
    """
    target = re.search(r"^test-ci:.*\n(\t.*\n?)+", makefile_text, re.MULTILINE)
    assert target is not None, "test-ci target not found in Makefile"
    return target.group(0)


def _test_ci_command(*overrides: str) -> list[str]:
    """The pytest command `make test-ci` would run (a dry run), with any `VAR=value` overrides applied.

    Under CI's py3.14 leg this test itself runs inside `make test-ci TEST_CI_COVERAGE=`, which hands that override
    to every child make through MAKEFLAGS, so the parent make's state is dropped along with the variable.
    """
    inherited = {"TEST_CI_COVERAGE", "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "MAKELEVEL"}
    env = {k: v for k, v in os.environ.items() if k not in inherited}
    make = shutil.which("make")
    assert make is not None, "`make` is not on PATH"
    result = subprocess.run(
        [make, "-s", "-n", "test-ci", *overrides], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, f"`make -n test-ci` failed:\n{result.stderr}"
    # The line that runs pytest ($(PYTEST) resolves to a path ending in `pytest`), not merely the last line printed.
    lines = result.stdout.splitlines()
    pytest_lines = [line for line in lines if any(Path(arg).name == "pytest" for arg in line.split())]
    assert len(pytest_lines) == 1, f"expected one pytest command in the dry run, got:\n{result.stdout}"
    return shlex.split(pytest_lines[0])


class TestCoverageReporting:
    def test_python_tests_run_with_coverage(self) -> None:
        # ci.yml's python-test job and `make check` both delegate to
        # `make test-ci` rather than each keeping its own copy of the pytest
        # invocation (issues #1207, #1209), so the flags live in that target.
        command = _test_ci_command()
        assert "--cov=sova" in command
        assert "--cov-report=xml" in command
        # The coverage floor (#1679): CI fails when line coverage drops under it.
        assert "--cov-fail-under=94" in command

    def test_the_uncovered_leg_runs_the_same_tests_and_gates_without_coverage(self) -> None:
        # CI's py3.14 leg clears TEST_CI_COVERAGE (#1622): only the coverage flags may differ from the 3.12 leg.
        covered = _test_ci_command()
        uncovered = _test_ci_command("TEST_CI_COVERAGE=")

        assert [arg for arg in covered if arg.startswith("--cov")], "the default must measure coverage"
        assert not [arg for arg in uncovered if arg.startswith("--cov")]
        assert [arg for arg in covered if not arg.startswith("--cov")] == uncovered

    def test_python_test_matrix_calls_the_shared_make_target(self, ci_text: str) -> None:
        job_block = _job_block(ci_text, "python-test")
        step = re.search(r"- name: Run tests\n(?:\s+(?!- )[^\n]*\n)*?\s+run: ([^\n]*)", job_block)
        assert step is not None, "`Run tests` step not found in python-test job"
        # The leg with `coverage: true`, whose coverage.xml is uploaded, keeps test-ci's coverage flags; any other
        # leg drops them. The same matrix field gates the upload (tests/test_ci_docs_only.py).
        # On a push to main rerun-failed-tests.sh runs that same target's recipe (tests/test_rerun_failed_tests.py).
        run = step.group(1).strip()
        assert "|| 'make test-ci' }}" in run
        assert run.endswith(" ${{ !matrix.coverage && 'TEST_CI_COVERAGE=' || '' }}")

    def test_check_runs_the_ci_invocation(self, makefile_text: str) -> None:
        # `make check` must run what CI runs, not a near copy of it (#1209).
        check = re.search(r"^check:([^#\n]*)", makefile_text, re.MULTILINE)
        assert check is not None, "check target not found in Makefile"
        assert "test-ci" in check.group(1).split()

    def test_python_tests_run_parallel_with_sysmon_and_timings(self, makefile_text: str) -> None:
        # COVERAGE_CORE lives in the recipe, not in ci.yml's step env, so
        # `make check` gets the same coverage core CI does.
        recipe = _test_ci_recipe(makefile_text)
        assert "COVERAGE_CORE=sysmon" in recipe
        assert "-n auto" in recipe
        assert "--durations=25" in recipe
        # Restates pyproject's global timeout, so make test-py and make test-ci agree.
        assert "--timeout=60" in recipe

    def test_sonar_consumes_coverage_xml(self, sonar_text: str) -> None:
        assert "sonar.python.coverage.reportPaths=${{ runner.temp }}/sova-coverage/coverage.xml" in sonar_text

    def test_sonar_never_runs_pytest_itself(self, sonar_text: str) -> None:
        # sonarcloud.yml downloads the coverage-xml artifact ci.yml's python-test
        # job already produced (issue #1187) rather than re-running the suite
        # itself just to generate coverage.xml a second time. The "no pytest"
        # substring check itself lives only in
        # tests/test_ci_docs_only.py::TestSonarCloudWorkflow::test_no_install_or_test_steps_remain
        # (which also covers pip install / setup-python) to avoid asserting
        # the same thing in two files.
        assert "coverage-xml" in sonar_text
        assert "download-artifact" in sonar_text

    def test_python_tests_runs_on_push_to_main(self, ci_text: str) -> None:
        # sonarcloud.yml's workflow_run trigger needs an artifact on a push to
        # main too, not just on pull requests. Asserts the positive contract
        # (the job runs unconditionally, and its artifact upload step is
        # gated only on the matrix leg, never on the event) rather than the
        # absence of one literal string: excluding push via
        # `if: github.event_name == 'pull_request'`, a `needs` gate, or an
        # event-scoped `if:` added to the upload step would all pass a
        # substring-absence check while still breaking the artifact
        # workflow_run depends on.
        job_block = _job_block(ci_text, "python-test")
        assert not re.search(r"^    (if|needs):", job_block, re.MULTILINE), (
            "python-test must have no job-level condition or dependency, so a push event is never excluded"
        )
        rest = job_block[job_block.index("- name: Upload coverage report") :]
        upload_step = rest[: rest.index("with:")]
        assert "github.event_name" not in upload_step, "the artifact upload must not exclude any event"


class TestSecretsScan:
    def test_gitleaks_config_exists_and_extends_default(self) -> None:
        text = GITLEAKS_CONFIG.read_text()
        assert "[extend]" in text
        assert "useDefault = true" in text

    def test_gitleaks_config_allowlists_egress_fixtures(self) -> None:
        text = GITLEAKS_CONFIG.read_text()
        assert "test_egress" in text

    def test_ci_runs_the_secrets_scan_in_a_required_job(self, ci_text: str) -> None:
        # Static Checks is a required status check, so a leak blocks the merge (#1679 moved the scan into it).
        job = yaml.safe_load(ci_text)["jobs"]["checks"]
        assert job["name"] == "Static Checks"
        [scan] = [step for step in job["steps"] if step.get("name") == "Run gitleaks"]
        assert scan["run"].startswith("gitleaks git ")

    def test_ci_secrets_scan_not_gated_on_docs_only(self, ci_text: str) -> None:
        # The scan must run on every change: a leaked credential in a markdown file is still a leak, so neither
        # its install nor its run may consult the docs-only detector.
        steps = yaml.safe_load(ci_text)["jobs"]["checks"]["steps"]
        for step in steps:
            if step.get("name") in ("Install gitleaks", "Run gitleaks"):
                assert "steps.decide" not in str(step.get("if", ""))

    def test_hook_runs_gitleaks_with_skip_fallback(self, hook_text: str) -> None:
        assert "gitleaks git" in hook_text
        assert "SKIP (gitleaks not installed)" in hook_text

    def test_hook_scans_history_not_working_tree(self, hook_text: str) -> None:
        # `gitleaks git` scans committed history so gitignored real secrets
        # (.env) are never read; `gitleaks dir` would leak them into findings.
        assert "gitleaks dir" not in hook_text
