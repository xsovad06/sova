"""Every bash script under invariants/ and .github/scripts/ answers --help, and a diff check fails closed (#1679).

`make test-bash` used to print FAIL for a script that failed --help and still exit 0, and six diff-based invariants
read `origin/<base>` through `2>/dev/null || true`, so an unreadable base ref looked like "no changes" and passed.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted([*REPO_ROOT.glob("invariants/*.sh"), *REPO_ROOT.glob(".github/scripts/*.sh")])

# The invariants that diff against origin/<base> (silent-revert-guard and cdn-integrity have their own handling).
DIFF_INVARIANTS = (
    "commit-format",
    "function-complexity",
    "no-ai-coauthor",
    "no-double-dash",
    "no-emojis",
    "structured-logging",
    "type-hints",
)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A one-commit repository with no remote at all."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "Test")
    (path / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    _git(path, "add", "a.py")
    _git(path, "commit", "-q", "-m", "chore(core): first")
    return path


def _run(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(REPO_ROOT / "invariants" / f"{script}.sh"), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_script_list_is_not_empty() -> None:
    assert len(SCRIPTS) > 10


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: str(path.relative_to(REPO_ROOT)))
def test_every_script_answers_help(script: Path) -> None:
    result = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "usage" in (result.stdout + result.stderr).lower()


@pytest.mark.parametrize("script", DIFF_INVARIANTS)
def test_an_unresolvable_base_fails_closed(repo: Path, script: str) -> None:
    result = _run(script, str(repo), "main")
    assert result.returncode == 1
    assert "origin/main cannot be resolved" in result.stderr


@pytest.mark.parametrize("script", DIFF_INVARIANTS)
def test_a_resolvable_base_with_no_changes_passes(repo: Path, script: str) -> None:
    _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
    result = _run(script, str(repo), "main")
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(not shutil.which("make"), reason="make not installed")
@pytest.mark.parametrize(("help_exit", "expected"), [(0, 0), (1, 2)], ids=["all-pass", "one-fails"])
def test_make_test_bash_exits_non_zero_when_a_script_fails_help(tmp_path: Path, help_exit: int, expected: int) -> None:
    """Run the real recipe against a miniature tree; `-o lint-bash` leaves ShellCheck out of it."""
    shutil.copy(REPO_ROOT / "Makefile", tmp_path / "Makefile")
    for directory in ("invariants", ".github/scripts"):
        (tmp_path / directory).mkdir(parents=True)
        (tmp_path / directory / "ok.sh").write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    (tmp_path / "invariants" / "bad.sh").write_text(f"#!/usr/bin/env bash\nexit {help_exit}\n", encoding="utf-8")

    result = subprocess.run(
        ["make", "-C", str(tmp_path), "-o", "lint-bash", "test-bash"], capture_output=True, text=True, check=False
    )

    assert result.returncode == expected, result.stdout + result.stderr
    if expected:
        assert "1 script(s) failed --help" in result.stderr
