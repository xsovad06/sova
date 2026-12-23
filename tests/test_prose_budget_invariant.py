"""Tests for ``invariants/prose-budget.sh``, run against a real ``sova`` CLI built from this checkout."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import INVARIANTS_DIR, InvariantRepo

SCRIPT = "prose-budget.sh"
_ROOT = INVARIANTS_DIR.parent


def _fake_sova(bin_dir: Path, body: str) -> str:
    """A PATH whose ``sova`` is the bash *body*."""
    bin_dir.mkdir()
    shim = bin_dir / "sova"
    shim.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    shim.chmod(0o755)
    return f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


@pytest.fixture
def sova_path(tmp_path: Path) -> str:
    """A PATH whose ``sova`` runs this checkout's CLI, whatever copy is installed."""
    # `-c` puts the current directory first on the path, so a stub package there would shadow this checkout.
    return _fake_sova(
        tmp_path / "bin",
        f'exec "{sys.executable}" -c \'import sys; sys.path.insert(0, "{_ROOT}"); '
        'from sova.cli.app import app; sys.argv[0] = "sova"; app()\' "$@"',
    )


def test_script_is_executable_and_handles_help() -> None:
    assert os.access(INVARIANTS_DIR / SCRIPT, os.X_OK)
    result = subprocess.run(["bash", str(INVARIANTS_DIR / SCRIPT), "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "prose-budget" in result.stdout


_SHORT_BODY = 'def f():\n    """Summary.\n' + "    text\n" * 7 + '    """\n    return 1\n'


@pytest.mark.parametrize(
    ("source", "fails"),
    [
        ("".join(f"# reason {i}\n" for i in range(7)) + "X = 1\n", True),
        (_SHORT_BODY, True),
        ("# one reason\nX = 1\n", False),
    ],
)
def test_fails_a_branch_whose_added_lines_break_a_rule(
    invariant_repo: InvariantRepo, sova_path: str, source: str, fails: bool
) -> None:
    invariant_repo.start_branch()
    invariant_repo.write("pkg/mod.py", source)
    invariant_repo.commit("feat(core): example")

    result = invariant_repo.run(SCRIPT, PATH=sova_path)

    assert result.returncode == (1 if fails else 0), result.stdout + result.stderr
    assert ("pkg/mod.py:" in result.stdout) is fails


def _stub_sova(root: Path, marker: str) -> None:
    """A regular ``sova`` package under *root* that only prints *marker* and its arguments."""
    core = root / "sova" / "core"
    core.mkdir(parents=True)
    for package in (core.parent, core):
        (package / "__init__.py").write_text("", encoding="utf-8")
    (core / "local_prose_rules.py").write_text("", encoding="utf-8")
    (root / "sova" / "cli").mkdir()
    (root / "sova" / "cli" / "__init__.py").write_text("", encoding="utf-8")
    (root / "sova" / "cli" / "app.py").write_text("", encoding="utf-8")
    (root / "sova" / "__main__.py").write_text(f'import sys\nprint("{marker}", *sys.argv[1:])\n', encoding="utf-8")


def _copy_script(root: Path) -> Path:
    script = root / "invariants" / SCRIPT
    script.parent.mkdir()
    shutil.copy(INVARIANTS_DIR / SCRIPT, script)
    return script


def test_its_own_checkout_runs_its_own_cli_from_any_directory(
    invariant_repo: InvariantRepo, sova_path: str, tmp_path: Path
) -> None:
    _stub_sova(invariant_repo.dir, "checked-cli")
    decoy = tmp_path / "decoy"
    _stub_sova(decoy, "decoy-cli")
    script = _copy_script(invariant_repo.dir)

    result = subprocess.run(
        ["bash", str(script), str(invariant_repo.dir)],
        cwd=decoy,
        env={**invariant_repo.env, "PATH": sova_path},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "checked-cli checks prose" in result.stdout
    assert "decoy-cli" not in result.stdout


def test_an_own_cli_that_cannot_be_imported_is_not_reported_as_findings(
    invariant_repo: InvariantRepo, sova_path: str
) -> None:
    _stub_sova(invariant_repo.dir, "checked-cli")
    (invariant_repo.dir / "sova" / "cli" / "app.py").write_text("import a_missing_dependency\n", encoding="utf-8")

    result = subprocess.run(
        ["bash", str(_copy_script(invariant_repo.dir)), str(invariant_repo.dir)],
        env={**invariant_repo.env, "PATH": sova_path},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 2, result.stdout + result.stderr
    assert "cannot import" in result.stdout
    assert "checked-cli" not in result.stdout


def test_another_repositorys_code_is_not_run(invariant_repo: InvariantRepo, sova_path: str) -> None:
    invariant_repo.start_branch()
    invariant_repo.write("pkg/mod.py", _SHORT_BODY)
    invariant_repo.commit("feat(core): example")
    _stub_sova(invariant_repo.dir, "foreign-cli")

    result = invariant_repo.run(SCRIPT, PATH=sova_path)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "pkg/mod.py:" in result.stdout
    assert "foreign-cli" not in result.stdout


def test_a_relative_script_path_never_trusts_the_checked_clone(
    invariant_repo: InvariantRepo, sova_path: str, tmp_path: Path
) -> None:
    other = invariant_repo.copy_to(tmp_path / "other")
    other.start_branch()
    other.write("pkg/mod.py", _SHORT_BODY)
    other.commit("feat(core): example")
    _stub_sova(other.dir, "foreign-cli")
    (other.dir / "invariants").mkdir()
    _copy_script(invariant_repo.dir)

    result = subprocess.run(
        ["bash", f"invariants/{SCRIPT}", str(other.dir)],
        cwd=invariant_repo.dir,
        env={**invariant_repo.env, "PATH": sova_path},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "pkg/mod.py:" in result.stdout
    assert "foreign-cli" not in result.stdout


def test_a_git_file_naming_this_repository_does_not_make_a_directory_trusted(
    invariant_repo: InvariantRepo, tmp_path: Path
) -> None:
    spoof = tmp_path / "spoof"
    _stub_sova(spoof, "foreign-cli")
    (spoof / ".git").write_text(f"gitdir: {invariant_repo.dir / '.git'}\n", encoding="utf-8")
    path = _fake_sova(tmp_path / "fake", 'echo "installed-cli $*"')

    result = subprocess.run(
        ["bash", str(_copy_script(invariant_repo.dir)), str(spoof)],
        env={**invariant_repo.env, "PATH": path},
        capture_output=True,
        text=True,
    )

    assert "installed-cli checks prose" in result.stdout, result.stdout + result.stderr
    assert "foreign-cli" not in result.stdout


def test_a_usage_error_from_the_cli_is_not_a_pass(invariant_repo: InvariantRepo, tmp_path: Path) -> None:
    result = invariant_repo.run(SCRIPT, PATH=_fake_sova(tmp_path / "fake", "exit 2"))

    assert result.returncode == 2, result.stdout + result.stderr


def test_without_a_sova_cli_it_fails(invariant_repo: InvariantRepo) -> None:
    path = "/usr/bin:/bin"
    if shutil.which("sova", path=path):
        pytest.skip("a system-wide sova is installed")

    result = invariant_repo.run(SCRIPT, PATH=path)

    assert result.returncode == 2, result.stdout + result.stderr
    assert "not on PATH" in result.stdout


def test_the_switch_turns_it_off(invariant_repo: InvariantRepo, sova_path: str) -> None:
    invariant_repo.start_branch()
    invariant_repo.write("pkg/mod.py", _SHORT_BODY)
    invariant_repo.commit("feat(core): example")

    result = invariant_repo.run(SCRIPT, PATH=sova_path, SOVA_VALIDATE_PROSE_BUDGET="false")

    assert result.returncode == 0
    assert "SKIP" in result.stdout
