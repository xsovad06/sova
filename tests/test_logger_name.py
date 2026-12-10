"""Tests for ``invariants/logger-name.sh``.

Every module logger under ``sova/`` is named ``log``. The default mode checks only
lines a branch adds; ``--all`` checks every tracked file. ``--all`` over this
repository itself runs in ``make lint`` and CI's invariants job (``make lint-tree``),
not here.
"""

from __future__ import annotations

import os
import subprocess

import pytest

from tests.conftest import INVARIANTS_DIR, InvariantRepo

SCRIPT = "logger-name.sh"
MODULE = "sova/core/example.py"


def add_line(repo: InvariantRepo, line: str, path: str = MODULE) -> subprocess.CompletedProcess[str]:
    """On a new branch, add ``line`` to ``path`` and run the invariant."""
    repo.start_branch()
    repo.write(path, f'"""Example module."""\n\n{line}\n')
    repo.commit("feat(core): example")
    return repo.run(SCRIPT)


def run_all(repo: InvariantRepo) -> subprocess.CompletedProcess[str]:
    """Run the whole-tree mode: every tracked file, regardless of what a diff touches."""
    return subprocess.run(
        ["bash", str(INVARIANTS_DIR / SCRIPT), "--all", str(repo.dir)],
        env=repo.env,
        capture_output=True,
        text=True,
    )


def test_script_is_executable_and_handles_help() -> None:
    assert os.access(INVARIANTS_DIR / SCRIPT, os.X_OK)
    result = subprocess.run(["bash", str(INVARIANTS_DIR / SCRIPT), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "--all" in result.stdout


def test_no_changes_passes(invariant_repo: InvariantRepo) -> None:
    invariant_repo.start_branch()
    assert invariant_repo.run(SCRIPT).returncode == 0


@pytest.mark.parametrize(
    "line",
    [
        pytest.param('log = get_logger(component="core.example")', id="named log"),
        pytest.param('log: BoundLogger = get_logger(component="core.example")', id="named log, annotated"),
        pytest.param('def f():\n    logger = get_logger(component="x")', id="a local inside a function"),
        # Known gap (docs/invariants.md): an indented module-level block is not checked either.
        pytest.param(
            'try:\n    logger = get_logger(component="x")\nexcept ImportError:\n    pass', id="known gap: try body"
        ),
        pytest.param("child = log.bind(run_id=1)", id="a bound child of log"),
        pytest.param("logger_name = 'sova'", id="a name sharing the prefix"),
        pytest.param("if _log == other:\n    pass", id="a comparison, not an assignment"),
        pytest.param("# _log = get_logger() was renamed", id="a comment"),
        pytest.param('audit = get_logger(component="audit")  # logger-name: a second, audit-only logger', id="exempt"),
    ],
)
def test_allowed(invariant_repo: InvariantRepo, line: str) -> None:
    result = add_line(invariant_repo, line)
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    "line",
    [
        pytest.param('_log = get_logger(component="core.example")', id="_log"),
        pytest.param('logger = get_logger(component="core.example")', id="logger"),
        pytest.param("_logger = make_logger()", id="_logger, whatever it is assigned"),
        pytest.param('logger: BoundLogger = get_logger(component="x")', id="annotated"),
        pytest.param('LOG = get_logger(component="x")', id="another name assigned get_logger"),
        pytest.param("lg = logging.getLogger(__name__)", id="another name assigned getLogger"),
        pytest.param('_log = get_logger(component="x")  # logger-name:', id="exemption without a reason"),
    ],
)
def test_rejected(invariant_repo: InvariantRepo, line: str) -> None:
    result = add_line(invariant_repo, line)
    assert result.returncode == 1
    assert f"{MODULE}:3: {line}" in result.stdout


def test_files_outside_sova_are_not_checked(invariant_repo: InvariantRepo) -> None:
    assert add_line(invariant_repo, "logger = get_logger()", path="tests/test_example.py").returncode == 0


def test_an_existing_name_does_not_fail_an_unrelated_edit(invariant_repo: InvariantRepo) -> None:
    invariant_repo.write(MODULE, "_log = get_logger()\n")
    invariant_repo.land_on_main("feat(core): legacy module")
    invariant_repo.start_branch()
    invariant_repo.write(MODULE, "_log = get_logger()\nVALUE = 1\n")
    invariant_repo.commit("feat(core): add a constant")
    assert invariant_repo.run(SCRIPT).returncode == 0


def test_a_line_the_base_rewrote_since_the_fork_is_not_blamed_on_the_branch(invariant_repo: InvariantRepo) -> None:
    """Added lines are measured from the fork point, not the base's tip."""
    invariant_repo.write(MODULE, "_log = get_logger()\n")
    invariant_repo.land_on_main("feat(core): legacy module")
    invariant_repo.start_branch()
    invariant_repo.write(MODULE, "_log = get_logger()\nVALUE = 1\n")
    invariant_repo.commit("feat(core): add a constant")
    invariant_repo.git("checkout", "-q", "main")
    invariant_repo.write(MODULE, "log = get_logger()\n")
    invariant_repo.land_on_main("refactor(core): rename the logger")
    invariant_repo.git("checkout", "-q", "feat/work")

    assert invariant_repo.run(SCRIPT).returncode == 0


def test_uncommitted_changes_are_checked_too(invariant_repo: InvariantRepo) -> None:
    invariant_repo.start_branch()
    invariant_repo.write(MODULE, "logger = get_logger()\n")
    invariant_repo.git("add", "-N", MODULE)
    assert invariant_repo.run(SCRIPT).returncode == 1


def test_a_failed_comparison_does_not_read_as_a_pass(invariant_repo: InvariantRepo) -> None:
    invariant_repo.start_branch()
    invariant_repo.git("update-ref", "-d", "refs/remotes/origin/main")
    result = invariant_repo.run(SCRIPT)
    assert result.returncode == 1
    assert "origin/main" in result.stdout


def test_the_line_number_survives_a_diff_prefix_setting(invariant_repo: InvariantRepo) -> None:
    """A user's diff.noprefix must not shift the parsed path."""
    invariant_repo.start_branch()
    invariant_repo.write(MODULE, "VALUE = 1\n_log = get_logger()\n")
    invariant_repo.commit("feat(core): example")
    invariant_repo.git("config", "diff.noprefix", "true")
    result = invariant_repo.run(SCRIPT)
    assert result.returncode == 1
    assert f"{MODULE}:2: _log = get_logger()" in result.stdout


def test_an_added_line_starting_with_plus_plus_is_not_a_file_header(invariant_repo: InvariantRepo) -> None:
    """In the diff, the added text "++ b/elsewhere.py" reads "+++ b/elsewhere.py", which is not a header."""
    invariant_repo.start_branch()
    invariant_repo.write(MODULE, 'NOTE = """\n++ b/elsewhere.py\n"""\n_log = get_logger()\n')
    invariant_repo.commit("feat(core): example")
    result = invariant_repo.run(SCRIPT)
    assert result.returncode == 1
    assert f"{MODULE}:4: _log = get_logger()" in result.stdout
    assert "elsewhere.py" not in result.stdout


class TestAllMode:
    def test_flags_a_name_no_diff_touches(self, invariant_repo: InvariantRepo) -> None:
        """The default mode grandfathers this logger; --all does not."""
        invariant_repo.write(MODULE, '"""Example."""\nlogger = get_logger()\n')
        invariant_repo.land_on_main("feat(core): legacy module")
        invariant_repo.start_branch()
        assert invariant_repo.run(SCRIPT).returncode == 0

        result = run_all(invariant_repo)

        assert result.returncode == 1
        assert f"{MODULE}:2: logger = get_logger()" in result.stdout

    def test_passes_when_every_logger_is_log_or_exempt(self, invariant_repo: InvariantRepo) -> None:
        invariant_repo.write(MODULE, "log = get_logger()\naudit = get_logger()  # logger-name: audit trail\n")
        invariant_repo.write("tests/test_example.py", "logger = get_logger()\n")
        invariant_repo.commit("feat(core): example")

        assert run_all(invariant_repo).returncode == 0

    def test_a_colour_or_column_grep_setting_does_not_hide_a_violation(self, invariant_repo: InvariantRepo) -> None:
        """The parsed "path:line:text" shape must not depend on the user's grep config."""
        invariant_repo.write(MODULE, "logger = get_logger()\n")
        invariant_repo.commit("feat(core): example")
        invariant_repo.git("config", "color.ui", "always")
        invariant_repo.git("config", "color.grep", "always")
        invariant_repo.git("config", "grep.column", "true")

        result = run_all(invariant_repo)

        assert result.returncode == 1
        assert f"{MODULE}:1: logger = get_logger()" in result.stdout

    def test_needs_no_resolvable_base(self, invariant_repo: InvariantRepo) -> None:
        invariant_repo.git("update-ref", "-d", "refs/remotes/origin/main")
        assert run_all(invariant_repo).returncode == 0
