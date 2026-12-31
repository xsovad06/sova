"""`sova pr post-merge` of a PR that changes SOVA itself: the sync replaces the code the command is running from."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

import pytest

from sova.git.pr_phases import POST_MERGE_FAILED_EXIT
from tests.process_fakes import FakeGh, add_origin, git, init_git_project

_THIS_CHECKOUT = Path(__file__).resolve().parents[1]


def _append(path: Path, line: str) -> None:
    path.write_text(f"{path.read_text(encoding='utf-8')}\n{line}\n", encoding="utf-8")


def _checkout_with_an_unsynced_merge(tmp_path: Path, *, breaks_the_start: bool) -> Path:
    """A checkout of SOVA whose origin/main holds a merge that adds a name to one module and imports it in another.

    With *breaks_the_start* it also imports, as SOVA starts, a dependency that is not installed yet."""
    root = init_git_project(tmp_path / "project")
    shutil.copytree(_THIS_CHECKOUT / "sova", root / "sova", ignore=shutil.ignore_patterns("__pycache__"))
    git(root, "add", "sova")
    git(root, "commit", "-q", "-m", "chore(cli): add the package")
    add_origin(root, tmp_path / "origin.git")

    other = tmp_path / "other-clone"
    git(tmp_path, "clone", "-q", str(tmp_path / "origin.git"), str(other))
    _append(other / "sova" / "adapters" / "base.py", "ADDED_BY_THE_MERGE = 1")
    _append(other / "sova" / "adapters" / "github.py", "from sova.adapters.base import ADDED_BY_THE_MERGE  # noqa")
    if breaks_the_start:
        _append(other / "sova" / "cli" / "app.py", "import a_dependency_not_installed_yet  # noqa")
    git(other, "commit", "-q", "-am", "feat(adapters): add a name and use it")
    git(other, "push", "-q", "origin", "main")
    return root


def _sync_on_every_gh_call(fake_gh: FakeGh, root: Path) -> None:
    """Pull *root* before `gh` answers, as another `post-merge` in the same checkout can."""
    gh = fake_gh.directory / "gh"
    stub = gh.rename(gh.with_name("gh-stub"))
    gh.write_text(f'#!/bin/sh\ngit -C "{root}" pull -q --ff-only origin main\nexec "{stub}" "$@"\n', encoding="utf-8")
    gh.chmod(0o755)


class _Case(NamedTuple):
    """What the merge and the run around it do, then what the command must print and how it must exit."""

    runs_from_the_synced_checkout: bool = True
    merge_breaks_the_start: bool = False
    moved_during_the_lookup: bool = False
    issue_close_exit: int = 0
    processes: int = 2
    failed: tuple[str, ...] = ()
    exit_code: int = 0


_CASES = {
    "synced-checkout": _Case(),
    "another-checkout": _Case(runs_from_the_synced_checkout=False, processes=1),
    "moved-before-its-own-sync": _Case(moved_during_the_lookup=True),
    "a-step-fails-in-the-new-process": _Case(
        issue_close_exit=1,
        failed=("FAILED linked issues: issue #12 not updated (see log)",),
        exit_code=POST_MERGE_FAILED_EXIT,
    ),
    "the-new-process-cannot-start": _Case(
        merge_breaks_the_start=True,
        processes=1,
        failed=(
            "FAILED other actions: the new process for the merged code died (exit 1), an action with no line above "
            "did not run or finish; fix the cause, then run `sova pr post-merge 7` again",
        ),
        exit_code=POST_MERGE_FAILED_EXIT,
    ),
}


@pytest.mark.parametrize("case", _CASES.values(), ids=_CASES.keys())
def test_the_steps_after_the_sync_run_code_that_fits_together(tmp_path: Path, fake_gh: FakeGh, case: _Case) -> None:
    root = _checkout_with_an_unsynced_merge(tmp_path, breaks_the_start=case.merge_breaks_the_start)
    merged = {
        "state": "MERGED",
        "baseRefName": "main",
        "headRefName": "feat/x",
        "headRefOid": "abc",
        "isCrossRepository": False,
        "mergeCommit": {"oid": "def"},
    }
    fake_gh.respond_json("pr", "view", "mergeCommit", payload=merged)
    fake_gh.respond_json("pr", "view", "--json body", payload={"body": "Closes #12"})
    fake_gh.respond("pr", "view", "--jq", ".state", stdout="MERGED\n")
    fake_gh.respond("pr list", stdout="[]")
    fake_gh.respond("issue list", stdout="")
    fake_gh.respond("issue", "close", "12", returncode=case.issue_close_exit)
    fake_gh.respond_json("issue", "view", "12", payload={"labels": []})
    if case.moved_during_the_lookup:
        _sync_on_every_gh_call(fake_gh, root)

    env = os.environ | {
        "PYTHONPATH": str(root if case.runs_from_the_synced_checkout else _THIS_CHECKOUT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "SOVA_GITHUB_REPO": "owner/repo",
        "SOVA_GITHUB_USER": "",
    }
    result = subprocess.run(
        [sys.executable, "-P", "-m", "sova", "pr", "post-merge", "7", "--project", str(root)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )

    lines = result.stdout.splitlines()
    output = result.stdout + result.stderr
    assert ("OK linked issues: issue #12 moved to done" in lines) is not bool(case.failed), output
    assert tuple(line for line in lines if line.startswith("FAILED")) == case.failed, output
    assert sum(line.startswith("OK sync:") for line in lines) == 1, output
    assert result.returncode == case.exit_code, output
    assert fake_gh.call_count("pr", "view", "mergeCommit") == case.processes
