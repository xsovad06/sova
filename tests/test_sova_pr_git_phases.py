"""`sova pr` phases that run git for real (issue #1337): the revert gate and audit scripts, check-text, post-merge.

The gate and audit tests drive every verdict token of the packaged scripts against a fixture repository with a
bare `origin`, a guard on `origin/main` that flags a deleted file, and a fake `gh` serving the PR's metadata.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tomllib
from collections.abc import Mapping
from fnmatch import fnmatch
from importlib.resources import files
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from typer.testing import CliRunner

from sova.cli.app import app
from sova.config.models import DEFAULT_COMMIT_SCOPES
from sova.git import pr_phases
from sova.git.worktree import GCResult
from tests.process_fakes import copy_git_template

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "sova" / "git" / "scripts"
# The prose double dash, spelled out so the repo's no-double-dash scan does not flag the fixtures.
DD = " " + "-" * 2 + " "
GH_USER = "alice"
runner = CliRunner()


def _invoke_pr(project: Path, *args: str) -> object:
    """Run `sova pr <args>` through the real context resolution: the project's loaded config and `gh auth token`.

    The project's repo and GitHub user come from the `SOVA_` environment overrides, which `load_config()` reads for
    any directory, so nothing in `sova.cli.commands` is patched.
    """
    # `dropped-files` runs in the working directory and takes no project option.
    scope = [] if args[0] == "dropped-files" else ["--project", str(project)]
    return runner.invoke(app, ["pr", *args, *scope])


@pytest.fixture
def gh_project_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """A project with a repo and no `github_user`, so context resolution never needs a `gh` credential."""
    monkeypatch.setenv("SOVA_GITHUB_REPO", "o/r")


LIVE_GUARD = """#!/usr/bin/env bash
# Honours SILENT_REVERT_RANGE: flags a range that deletes a file.
r="$SILENT_REVERT_RANGE"
git -C "$1" rev-list "$r" >/dev/null 2>&1 || { echo "unresolvable range" >&2; exit 2; }
if git -C "$1" diff --name-only --diff-filter=D "${r%%..*}" "${r##*..}" | grep -q .; then
  echo "FLAGGED: deletes a file"
  exit 1
fi
"""
SQUASH_ONLY = '{"mergeCommitAllowed": false, "rebaseMergeAllowed": false, "squashMergeAllowed": true}'
REBASE_ONLY = '{"mergeCommitAllowed": false, "rebaseMergeAllowed": true, "squashMergeAllowed": false}'
SEVERAL = '{"mergeCommitAllowed": true, "rebaseMergeAllowed": true, "squashMergeAllowed": true}'
DEAD_GUARD = "#!/usr/bin/env bash\n# Mentions SILENT_REVERT_RANGE but passes anything.\nexit 0\n"
FAKE_GH = """#!/usr/bin/env bash
[ -z "${FAKE_GH_FAIL:-}" ] || { echo "HTTP 502" >&2; exit 1; }
echo "$1 $2 as ${GH_TOKEN:-nobody}" >> "${FAKE_GH_LOG:-/dev/null}"
case "$1 $2" in
"auth token") echo "token-for-$4" ;;
"repo view")
  [ -z "${FAKE_FAIL_ALLOWED:-}" ] || { echo "HTTP 502" >&2; exit 1; }
  echo "$FAKE_ALLOWED" ;;
"pr view")
  case "$*" in
  *--repo*baseRefName*) printf '{"baseRefName": "%s"}\\n' "$FAKE_BASE" ;;
  *baseRefName*) echo "$FAKE_BASE" ;;
  *headRefOid*) echo "$FAKE_HEAD" ;;
  *title*) echo "${FAKE_TITLE:-feat(x): add things}" ;;
  *mergeCommit*) echo "$FAKE_MERGE_SHA" ;;
  *length*) echo "${FAKE_COUNT:-1}" ;;
  *messageHeadline*)
    [ -z "${FAKE_FAIL_SUBJECTS:-}" ] || { echo "HTTP 502" >&2; exit 1; }
    printf '%s\\n' "$FAKE_SUBJECTS" ;;
  esac ;;
esac
"""


def _executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _git(cwd: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=dict(env) if env is not None else None
    ).stdout.strip()


def _commit(cwd: Path, message: str, env: Mapping[str, str] | None = None) -> str:
    _git(cwd, "add", "-A", env=env)
    _git(cwd, "commit", "-q", "-m", message, env=env)
    return _git(cwd, "rev-parse", "HEAD", env=env)


# Isolated from the developer's git config, with a fixed identity: every test runs under it, and so does the
# template build, which therefore makes the same commits whichever test asks for it first.
_GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def _build_origin_and_primary(root: Path, env: Mapping[str, str]) -> None:
    """A bare `origin.git` and its clone `primary`, whose main carries a live and a dead guard, pushed."""
    _git(root, "init", "-q", "--bare", "-b", "main", str(root / "origin.git"), env=env)
    primary = root / "primary"
    _git(root, "clone", "-q", str(root / "origin.git"), str(primary), env=env)
    _git(primary, "checkout", "-q", "-b", "main", env=env)
    _git(primary, "config", "user.email", "test@example.com", env=env)
    (primary / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    (primary / "keep.txt").write_text("keep\n", encoding="utf-8")
    (primary / "invariants").mkdir()
    _executable(primary / "invariants" / "silent-revert-guard.sh", LIVE_GUARD)
    _executable(primary / "invariants" / "dead.sh", DEAD_GUARD)
    _commit(primary, "chore(core): base", env)
    _git(primary, "push", "-q", "origin", "main", env=env)


class Fixture:
    """A primary clone of a bare origin whose main carries a live and a dead guard; `gh` and `python3` are fakes."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        for key, value in {**_GIT_ENV, "FAKE_BASE": "main", "FAKE_ALLOWED": SQUASH_ONLY}.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("SOVA_GITHUB_REPO", "o/r")
        monkeypatch.setenv("SOVA_GITHUB_USER", GH_USER)
        self.gh_log = tmp_path / "gh.log"
        monkeypatch.setenv("FAKE_GH_LOG", str(self.gh_log))
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _executable(bin_dir / "gh", FAKE_GH)
        # The CLI resolves the loaded merge_method ("auto" here) to FAKE_ALLOWED's one method, which decides the replay.
        _executable(bin_dir / "python3", "#!/usr/bin/env bash\nexit 1\n")
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        # The git state below is built once per xdist worker, under the same git environment, and copied here.
        self.dir = copy_git_template(_build_origin_and_primary, tmp_path, env=_GIT_ENV) / "primary"

    def git(self, *args: str) -> str:
        return _git(self.dir, *args)

    def write(self, name: str, text: str) -> None:
        (self.dir / name).write_text(text, encoding="utf-8")

    def commit(self, message: str) -> str:
        return _commit(self.dir, message)

    def open_pr(self, change: str) -> str:
        """Commit *change* on a PR branch off main, publish it as refs/pull/7/head and return its head."""
        self.git("checkout", "-q", "-b", "feat/x", "main")
        if change == "add":
            self.write("new.txt", "new\n")
        elif change == "delete":
            self.git("rm", "-q", "keep.txt")
        elif change == "edit":
            self.write("a.txt", "ONE from the PR\ntwo\n")
        head = self.commit(f"feat(x): {change}")
        self.git("push", "-q", "origin", "+HEAD:refs/pull/7/head")
        self.git("checkout", "-q", "main")
        self.monkeypatch.setenv("FAKE_HEAD", head)
        return head

    def invoke(self, *args: str) -> object:
        return _invoke_pr(self.dir, *args)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    return Fixture(tmp_path, monkeypatch)


def _last(result: object) -> str:
    return result.output.strip().splitlines()[-1]  # type: ignore[attr-defined]


@pytest.mark.usefixtures("no_cli_provider_init")
class TestRevertGate:
    def test_pass_names_the_gated_head(self, repo: Fixture) -> None:
        head = repo.open_pr("add")
        result = repo.invoke("revert-gate", "7")
        assert _last(result) == f"GATE_PASS {head}"
        assert result.exit_code == 0

    def test_the_script_runs_as_the_configured_github_user(self, repo: Fixture) -> None:
        """The packaged script's `gh` calls carry the token resolved for `github_user`, as the Python phases do."""
        repo.open_pr("add")
        repo.invoke("revert-gate", "7")
        calls = repo.gh_log.read_text(encoding="utf-8").splitlines()
        script_calls = [c for c in calls if not c.startswith("auth token")]
        assert script_calls
        assert all(c.endswith(f"as token-for-{GH_USER}") for c in script_calls), calls

    @pytest.mark.parametrize(
        ("setup", "token"),
        [
            ({"change": "delete"}, "GATE_FAIL"),
            ({"change": "add", "SILENT_REVERT_GUARD": "invariants/absent.sh"}, "GATE_SKIPPED"),
            ({"change": "add", "SILENT_REVERT_GUARD": "invariants/dead.sh"}, "GUARD_NOT_LIVE"),
            ({"change": "edit", "moved_base": True}, "GATE_CONFLICT"),
            ({"change": "edit", "moved_base": True, "FAKE_ALLOWED": REBASE_ONLY}, "GATE_REPLAY_CONFLICT"),
            ({"change": "add", "FAKE_BASE": ""}, "GATE_ERROR"),
            # Where `sova pr merge` would refuse (#1709), the gate picks no replay of its own.
            ({"change": "add", "FAKE_ALLOWED": SEVERAL}, "GATE_ERROR"),
        ],
    )
    def test_each_verdict(self, repo: Fixture, monkeypatch: pytest.MonkeyPatch, setup: dict, token: str) -> None:
        repo.open_pr(setup["change"])
        if setup.get("moved_base"):
            repo.write("a.txt", "ONE from main\ntwo\n")
            repo.commit("fix(core): edit a on main")
            repo.git("push", "-q", "origin", "main")
        for key in ("SILENT_REVERT_GUARD", "FAKE_ALLOWED", "FAKE_BASE"):
            if key in setup:
                monkeypatch.setenv(key, setup[key])
        result = repo.invoke("revert-gate", "7")
        assert _last(result).split(":")[0] == token, result.output
        assert result.exit_code == pr_phases.VERDICTS["revert-gate"][token]

    def test_auto_with_several_methods_names_them_and_the_setting(self, repo: Fixture, monkeypatch) -> None:
        repo.open_pr("add")
        monkeypatch.setenv("FAKE_ALLOWED", SEVERAL)
        result = repo.invoke("revert-gate", "7")
        assert "(merge, rebase, squash)" in _last(result)
        assert "integration.merge_method" in _last(result)

    @pytest.mark.parametrize("allowed", [{"FAKE_ALLOWED": SEVERAL}, {"FAKE_FAIL_ALLOWED": "1"}])
    def test_a_queued_merge_needs_no_resolved_method(self, repo: Fixture, monkeypatch, allowed: dict) -> None:
        """`sova pr merge` enqueues without a method, so the gate judges the queue's merge as one merged result."""
        repo.open_pr("add")
        monkeypatch.setenv("SOVA_INTEGRATION_MERGE_QUEUE_ENABLED", "true")
        for key, value in allowed.items():
            monkeypatch.setenv(key, value)
        result = repo.invoke("revert-gate", "7")
        assert _last(result).startswith("GATE_PASS"), result.output
        assert "Merge method: queue; replay: merged" in result.output

    def test_unreadable_allowed_methods_end_the_gate_as_an_error(self, repo: Fixture, monkeypatch) -> None:
        repo.open_pr("add")
        monkeypatch.setenv("FAKE_FAIL_ALLOWED", "1")
        result = repo.invoke("revert-gate", "7")
        assert _last(result).startswith("GATE_ERROR: cannot read the merge methods"), result.output
        assert result.exit_code == pr_phases.VERDICTS["revert-gate"]["GATE_ERROR"]

    @pytest.mark.parametrize("allowed", [{"FAKE_ALLOWED": SEVERAL}, {"FAKE_FAIL_ALLOWED": "1"}])
    def test_a_base_without_the_guard_skips_before_the_method_matters(
        self, repo: Fixture, monkeypatch, allowed: dict
    ) -> None:
        """An unresolved `auto` must not stop a gate the base has no guard for: it still ends GATE_SKIPPED."""
        repo.open_pr("add")
        monkeypatch.setenv("SILENT_REVERT_GUARD", "invariants/absent.sh")
        for key, value in allowed.items():
            monkeypatch.setenv(key, value)
        result = repo.invoke("revert-gate", "7")
        assert _last(result).startswith("GATE_SKIPPED"), result.output
        assert result.exit_code == pr_phases.VERDICTS["revert-gate"]["GATE_SKIPPED"]


def _lines(n: int, prefix: str = "line") -> str:
    """*n* distinct lines long enough for the real guard to compare."""
    return "".join(f"{prefix} {i} content here\n" for i in range(n))


@pytest.mark.usefixtures("no_cli_provider_init")
class TestRevertGateTitleScope:
    """GATE_TITLE_SCOPE (#1650), judged by this repository's own guard on origin/main: a merged result is one commit
    titled with the PR title, so a title whose scope does not cover the PR's deletions fails where its commits pass."""

    @pytest.fixture
    def gate(self, repo: Fixture, monkeypatch: pytest.MonkeyPatch) -> Fixture:
        monkeypatch.setenv("SOVA_COMMIT_SCOPES", json.dumps(list(DEFAULT_COMMIT_SCOPES)))
        guard = (REPO_ROOT / "invariants" / "silent-revert-guard.sh").read_text(encoding="utf-8")
        _executable(repo.dir / "invariants" / "silent-revert-guard.sh", guard)
        for name, n in (("sova/db/models.py", 80), ("docs/guide.md", 30)):
            (repo.dir / name).parent.mkdir(parents=True, exist_ok=True)
            repo.write(name, _lines(n))
        # Dated outside the guard's 72 hour window, so deleting it is not undoing recent work.
        with monkeypatch.context() as dated:
            dated.setenv("GIT_AUTHOR_DATE", "2020-01-01T12:00:00+00:00")
            dated.setenv("GIT_COMMITTER_DATE", "2020-01-01T12:00:00+00:00")
            repo.commit("chore(core): seed")
        repo.git("push", "-q", "origin", "main")
        return repo

    @staticmethod
    def _open(repo: Fixture, message: str, title: str, change: str) -> None:
        repo.git("checkout", "-q", "-b", "feat/x", "main")
        if change == "trim":
            repo.write("sova/db/models.py", _lines(5))
        elif change == "drop-guide":
            repo.git("rm", "-q", "docs/guide.md")
        elif change == "drop-fresh":
            repo.write("sova/db/fresh.py", _lines(2))
        repo.monkeypatch.setenv("FAKE_HEAD", repo.commit(message))
        repo.git("push", "-q", "origin", "+HEAD:refs/pull/7/head")
        repo.git("checkout", "-q", "main")
        repo.monkeypatch.setenv("FAKE_TITLE", title)

    def test_a_title_that_does_not_cover_passing_commits_gets_a_scope_that_passes(self, gate: Fixture) -> None:
        self._open(gate, "refactor(db): trim models", "refactor(cli): trim models", "trim")
        result = gate.invoke("revert-gate", "7")
        assert _last(result) == "GATE_TITLE_SCOPE: db; run: gh pr edit 7 --title 'refactor(db): trim models'", (
            result.output
        )
        assert result.exit_code == pr_phases.VERDICTS["revert-gate"]["GATE_TITLE_SCOPE"]

        gate.monkeypatch.setenv("FAKE_TITLE", "refactor(db): trim models")
        assert _last(gate.invoke("revert-gate", "7")).startswith("GATE_PASS ")

    @pytest.mark.parametrize(
        ("title", "expected"),
        [("refactor(cli): trim models", "refactor(db): trim models"), ("fix(db): trim", "fix(db): trim")],
    )
    def test_title_scope_prints_the_covering_title(
        self, gate: Fixture, monkeypatch: pytest.MonkeyPatch, title: str, expected: str
    ) -> None:
        """/pr's check over the branch's own diff against its base (#1650)."""
        gate.git("checkout", "-q", "-b", "feat/y")
        gate.write("sova/db/models.py", _lines(5))
        gate.commit("refactor(db): trim models")
        monkeypatch.chdir(gate.dir)
        result = runner.invoke(app, ["pr", "title-scope", title])
        assert result.exit_code == 0, result.output
        assert _last(result) == expected

    def test_title_scope_from_a_subdirectory_still_finds_the_guard(
        self, gate: Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The guard is looked up at the checkout's top level, not below the directory the command runs in (#1650)."""
        gate.git("checkout", "-q", "-b", "feat/y")
        gate.write("sova/db/models.py", _lines(5))
        gate.commit("refactor(db): trim models")
        monkeypatch.chdir(gate.dir / "sova" / "db")
        result = runner.invoke(app, ["pr", "title-scope", "refactor(cli): trim models"])
        assert result.exit_code == 0, result.output
        assert _last(result) == "refactor(db): trim models"

    @pytest.mark.parametrize("guard_state", ["absent", "ported"])
    def test_title_scope_keeps_the_title_without_the_guard(
        self, gate: Fixture, monkeypatch: pytest.MonkeyPatch, guard_state: str
    ) -> None:
        """Another project's scope names mean other paths, so only a checkout whose guard has this map is fitted
        (#1650), even when a port keeps the file name (#1723)."""
        gate.git("checkout", "-q", "-b", "feat/y")
        if guard_state == "absent":
            gate.git("rm", "-q", "invariants/silent-revert-guard.sh")
        else:
            guard = gate.dir / "invariants" / "silent-revert-guard.sh"
            guard.write_text(guard.read_text(encoding="utf-8").replace('"sova/db/"', '"app/db/"'), encoding="utf-8")
        gate.write("sova/db/models.py", _lines(5))
        gate.commit("refactor(db): trim models")
        monkeypatch.chdir(gate.dir)
        result = runner.invoke(app, ["pr", "title-scope", "refactor(cli): trim models"])
        assert result.exit_code == 0, result.output
        assert _last(result) == "refactor(cli): trim models"

    def test_title_scope_reports_an_error_when_the_branch_cannot_be_diffed(
        self, gate: Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed diff is an ERROR line, never the unchanged title read as a passing check (#1650)."""
        gate.git("checkout", "-q", "-b", "feat/y")
        gate.write("sova/db/models.py", _lines(5))
        gate.commit("refactor(db): trim models")
        gate.git("update-ref", "-d", "refs/remotes/origin/main")
        monkeypatch.chdir(gate.dir)
        result = runner.invoke(app, ["pr", "title-scope", "refactor(cli): trim models"])
        assert result.exit_code == pr_phases.ERROR_EXIT
        assert "ERROR: Unable to diff the branch against origin/main:" in result.output

    @pytest.mark.parametrize(
        ("message", "title", "change"),
        [
            pytest.param("refactor(cli): trim models", "refactor(cli): trim models", "trim", id="own commits fail"),
            pytest.param("docs(docs): drop the guide", "refactor(cli): drop the guide", "drop-guide", id="protected"),
            pytest.param("refactor(core): drop fresh", "refactor(cli): drop fresh", "drop-fresh", id="undone narrow"),
            pytest.param("refactor(core): drop fresh", "refactor(core): drop fresh", "drop-fresh", id="undone wide"),
        ],
    )
    def test_a_real_revert_signal_stays_gate_fail(self, gate: Fixture, message: str, title: str, change: str) -> None:
        if change == "drop-fresh":
            gate.write("sova/db/fresh.py", _lines(2) + _lines(40, "fresh"))
            gate.commit("feat(db): add fresh work")
            gate.git("push", "-q", "origin", "main")
        self._open(gate, message, title, change)
        result = gate.invoke("revert-gate", "7")
        assert _last(result) == "GATE_FAIL", result.output
        assert result.exit_code == pr_phases.VERDICTS["revert-gate"]["GATE_FAIL"]
        if message.startswith("refactor(cli)"):
            assert "deleted 75 lines from sova/db/models.py" in result.output.split("own commits fail")[1]

    def test_an_out_of_scope_count_beside_a_protected_deletion_stays_gate_fail(self, gate: Fixture) -> None:
        """FINDINGS and FLAGGED must differ: a scope suggestion that owns the trimmed file must not hide the
        protected-file deletion beside it (#1650)."""
        gate.git("checkout", "-q", "-b", "feat/x", "main")
        gate.write("sova/db/models.py", _lines(5))
        gate.commit("refactor(db): trim models")
        gate.git("rm", "-q", "docs/guide.md")
        gate.monkeypatch.setenv("FAKE_HEAD", gate.commit("docs(docs): drop the guide"))
        gate.git("push", "-q", "origin", "+HEAD:refs/pull/7/head")
        gate.git("checkout", "-q", "main")
        gate.monkeypatch.setenv("FAKE_TITLE", "refactor(cli): trim models and drop the guide")
        result = gate.invoke("revert-gate", "7")
        assert _last(result) == "GATE_FAIL", result.output
        assert "deleted docs/guide.md entirely" in result.output
        assert "GATE_TITLE_SCOPE" not in result.output

    def test_a_breaking_change_marker_is_named_not_misreported(self, gate: Fixture) -> None:
        self._open(gate, "refactor(db): trim models", "refactor(cli)!: trim models", "trim")
        result = gate.invoke("revert-gate", "7")
        assert _last(result) == "GATE_FAIL", result.output
        assert "breaking-change marker" in result.output
        assert "not a type(scope)" not in result.output

    def test_never_suggests_a_scope_the_project_does_not_configure(self, gate: Fixture) -> None:
        """No configured scope is in the guard's map, so there is no candidate: never a fallback to core (#1650)."""
        gate.monkeypatch.setenv("SOVA_COMMIT_SCOPES", json.dumps(["myown", "other"]))
        self._open(gate, "refactor(db): trim models", "refactor(myown): trim models", "trim")
        result = gate.invoke("revert-gate", "7")
        assert _last(result) == "GATE_FAIL", result.output
        assert "No configured scope covers" in result.output

    def test_the_title_is_fitted_in_the_gates_own_shell(self) -> None:
        """#1680: fit_title's locale change in a $(...) fork crashed Homebrew bash (SIGSEGV in libintl's setlocale)
        about once in ten gate runs under load, and the gate then answered GATE_FAIL instead of GATE_TITLE_SCOPE."""
        script = (SCRIPTS / "revert-gate.sh").read_text(encoding="utf-8")
        assert "fit_title() {" in script
        assert "$(fit_title" not in script

    def test_a_widened_title_stays_within_the_line_limit(self, gate: Fixture) -> None:
        """A 72-character title whose covering scope is longer is cut the way truncate_commit_line() cuts it."""
        from sova.core.steps.commit_convention import MAX_LINE_LENGTH, truncate_commit_line

        subject = ("trim the models down " * 4)[: MAX_LINE_LENGTH - len("refactor(cli): ") - 1] + "x"
        title = f"refactor(cli): {subject}"
        assert len(title) == MAX_LINE_LENGTH
        gate.monkeypatch.setenv("SOVA_COMMIT_SCOPES", json.dumps(["cli", "core"]))
        self._open(gate, "refactor(db): trim models", title, "trim")
        result = gate.invoke("revert-gate", "7")
        expected = truncate_commit_line(f"refactor(core): {subject}")
        assert len(expected) <= MAX_LINE_LENGTH
        assert _last(result) == f"GATE_TITLE_SCOPE: core; run: gh pr edit 7 --title '{expected}'", result.output


@pytest.mark.usefixtures("no_cli_provider_init")
class TestRevertAudit:
    def land(self, repo: Fixture, change: str) -> None:
        head = repo.open_pr(change)
        repo.git("merge", "-q", "--ff-only", "feat/x")
        repo.git("push", "-q", "origin", "main")
        repo.monkeypatch.setenv("FAKE_MERGE_SHA", head)

    @pytest.mark.parametrize(
        ("change", "env", "token"),
        [
            ("add", {}, "AUDIT_PASS"),
            ("delete", {}, "AUDIT_FAIL"),
            ("add", {"SILENT_REVERT_GUARD": "invariants/absent.sh"}, "AUDIT_SKIPPED"),
            ("add", {"SILENT_REVERT_GUARD": "invariants/dead.sh"}, "GUARD_NOT_LIVE"),
            ("add", {"FAKE_MERGE_SHA": ""}, "AUDIT_UNRESOLVED"),
        ],
    )
    def test_each_verdict(
        self, repo: Fixture, monkeypatch: pytest.MonkeyPatch, change: str, env: dict, token: str
    ) -> None:
        self.land(repo, change)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        result = repo.invoke("revert-audit", "7")
        assert _last(result).split(":")[0] == token, result.output
        assert result.exit_code == pr_phases.VERDICTS["revert-audit"][token]

    def test_an_unreadable_subject_list_is_unresolved_never_a_squash_audit(self, repo: Fixture) -> None:
        """A failed `gh pr view` must not leave an empty list that selects the squash range and passes."""
        repo.git("checkout", "-q", "-b", "feat/two", "main")
        repo.write("one.txt", "1\n")
        repo.commit("feat(x): one")
        repo.write("two.txt", "2\n")
        head = repo.commit("feat(x): two (#7)")
        repo.git("checkout", "-q", "main")
        repo.git("merge", "-q", "--ff-only", "feat/two")
        repo.git("push", "-q", "origin", "main")
        repo.monkeypatch.setenv("FAKE_MERGE_SHA", head)
        repo.monkeypatch.setenv("FAKE_COUNT", "2")
        repo.monkeypatch.setenv("FAKE_FAIL_SUBJECTS", "1")
        result = repo.invoke("revert-audit", "7")
        assert _last(result).startswith("AUDIT_UNRESOLVED"), result.output
        assert result.exit_code == pr_phases.VERDICTS["revert-audit"]["AUDIT_UNRESOLVED"]

    def test_a_squash_of_a_long_pr_onto_a_short_history_is_still_audited(
        self, repo: Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The PR had more commits than the base has ancestors, so the wide window cannot exist: the squash decides."""
        repo.write("squashed.txt", "all of the PR\n")
        head = repo.commit("feat(x): squashed (#7)")
        repo.git("push", "-q", "origin", "main")
        monkeypatch.setenv("FAKE_MERGE_SHA", head)
        monkeypatch.setenv("FAKE_COUNT", "40")
        monkeypatch.setenv("FAKE_SUBJECTS", "feat(x): first piece\nfeat(x): second piece")
        result = repo.invoke("revert-audit", "7")
        assert "squash merge" in result.output
        assert _last(result) == "AUDIT_PASS", result.output

    def test_a_short_history_without_a_squash_suffix_stays_unresolved(
        self, repo: Fixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo.write("other.txt", "x\n")
        head = repo.commit("feat(x): something else")
        repo.git("push", "-q", "origin", "main")
        monkeypatch.setenv("FAKE_MERGE_SHA", head)
        monkeypatch.setenv("FAKE_COUNT", "40")
        monkeypatch.setenv("FAKE_SUBJECTS", "feat(x): first piece\nfeat(x): second piece")
        result = repo.invoke("revert-audit", "7")
        assert _last(result).startswith("AUDIT_UNRESOLVED"), result.output


@pytest.mark.usefixtures("no_cli_provider_init")
class TestDroppedFilesCommand:
    """`sova pr dropped-files` through its entrypoint: the token and the exit-code mapping."""

    def check(self, repo: Fixture, *, drop: bool) -> object:
        head = repo.open_pr("add")
        repo.git("update-ref", "refs/integrate-backup/7", head)
        repo.git("checkout", "-q", "feat/x")
        if drop:
            repo.git("reset", "-q", "--hard", "main")
        repo.monkeypatch.chdir(repo.dir)
        return repo.invoke("dropped-files", "7", "main")

    def test_a_clean_rebase_passes(self, repo: Fixture) -> None:
        result = self.check(repo, drop=False)
        assert _last(result) == "DROPPED_FILE_CHECK_PASS", result.output
        assert result.exit_code == pr_phases.VERDICTS["dropped-files"]["DROPPED_FILE_CHECK_PASS"] == 0

    def test_a_rebase_that_drops_a_file_fails(self, repo: Fixture) -> None:
        result = self.check(repo, drop=True)
        assert "DROPPED: new.txt" in result.output
        assert _last(result).startswith("DROPPED_FILE_CHECK_FAIL"), result.output
        assert result.exit_code == pr_phases.VERDICTS["dropped-files"]["DROPPED_FILE_CHECK_FAIL"] == 60


class TestCheckText:
    async def test_reports_each_hit_on_the_branch_and_the_body_only(self, repo: Fixture) -> None:
        repo.write("old.txt", "x\n")
        repo.commit(f"chore(core): an old base commit{DD}not this branch's")
        repo.git("update-ref", "refs/remotes/origin/main", "HEAD")
        repo.git("checkout", "-q", "-b", "feat/y")
        repo.write("b.txt", "b\n")
        repo.commit(f"feat(x): add b{DD}with a dash\n\nCo-authored-by: Claude <noreply@anthropic.com>")
        body = (
            f"## Summary\nText{DD}prose dash\n`a{DD}b` in code\n```bash\ngit log{DD}path\n```\nCloses #42\nFixes #12\n"
        )
        hits = await pr_phases.check_text(repo.dir, "main", body, issue="42")
        assert any(h.startswith("attribution in commit") and "Co-authored-by" in h for h in hits)
        assert any(h.startswith("double dash in commit") and "add b" in h for h in hits)
        assert f"double dash in the PR body, line 2: Text{DD}prose dash" in hits
        assert "the PR body would close #12, not only #42" in hits
        assert not any("old base commit" in h or "git log" in h or f"a{DD}b" in h for h in hits)
        assert len(hits) == 5

    async def test_another_identity_is_a_hit(self, repo: Fixture, monkeypatch: pytest.MonkeyPatch) -> None:
        repo.git("update-ref", "refs/remotes/origin/main", "HEAD")
        monkeypatch.setenv("GIT_AUTHOR_EMAIL", "someone@else.example")
        repo.write("c.txt", "c\n")
        repo.commit("feat(x): add c")
        assert await pr_phases.check_text(repo.dir, "main", "Closes #1\n", issue="1") == [
            "identity: someone@else.example is not the configured user.email test@example.com"
        ]

    async def test_clean_text_has_no_hit(self, repo: Fixture) -> None:
        repo.git("update-ref", "refs/remotes/origin/main", "HEAD")
        repo.write("d.txt", "d\n")
        repo.commit("feat(x): add d")
        assert await pr_phases.check_text(repo.dir, "main", "## Summary\nFine.\n", issue="") == []


@pytest.mark.usefixtures("no_cli_provider_init")
class TestPostMerge:
    """A merged, non-fork PR whose branch has a worktree and a remote copy."""

    def merged(self, repo: Fixture, *, fork: bool = False, dirty: bool = False) -> Path:
        repo.open_pr("add")
        repo.git("push", "-q", "origin", "feat/x")
        repo.git("merge", "-q", "--ff-only", "feat/x")
        repo.git("push", "-q", "origin", "main")
        worktree = repo.dir.parent / "wt"
        repo.git("worktree", "add", "-q", str(worktree), "feat/x")
        if dirty:
            (worktree / "new.txt").write_text("uncommitted\n", encoding="utf-8")
        head = repo.git("rev-parse", "feat/x")
        view = {
            "state": "MERGED",
            "baseRefName": "main",
            "headRefName": "feat/x",
            "headRefOid": head,
            "isCrossRepository": fork,
        }
        repo.monkeypatch.setattr(pr_phases, "pr_view", AsyncMock(return_value={**view, "mergeCommit": {"oid": ""}}))
        repo.monkeypatch.setattr("sova.git.worktree.cleanup_by_issue_state", AsyncMock(return_value=GCResult()))
        return worktree

    def run(self, repo: Fixture, issues: tuple[list[str], bool] = (["issue #42 moved to done"], True)) -> object:
        with patch("sova.cli.commands.pr.apply_merged_pr_issues", AsyncMock(return_value=issues)):
            return repo.invoke("post-merge", "7")

    def test_cleans_up_everything(self, repo: Fixture) -> None:
        worktree = self.merged(repo)
        result = self.run(repo)
        assert result.exit_code == 0, result.output
        assert f"OK worktree removed: {worktree}" in result.output
        assert "OK local branch deleted: feat/x" in result.output
        assert "OK remote branch deleted: feat/x" in result.output
        assert "OK linked issues: issue #42 moved to done" in result.output
        assert not worktree.exists()
        assert repo.git("ls-remote", "--heads", "origin", "feat/x") == ""

    def test_a_dirty_worktree_is_kept_named_and_the_rest_still_runs(self, repo: Fixture) -> None:
        worktree = self.merged(repo, dirty=True)
        result = self.run(repo)
        assert f"KEPT worktree {worktree}:" in result.output
        assert worktree.joinpath("new.txt").read_text(encoding="utf-8") == "uncommitted\n"
        assert "KEPT local branch feat/x: it is checked out in a worktree" in result.output
        assert "OK linked issues" in result.output
        assert "OK cleanup --all" in result.output
        assert result.exit_code == 0  # kept, not failed: nothing was lost and the lines name what stayed

    def test_a_fork_pr_keeps_the_remote_branch(self, repo: Fixture) -> None:
        self.merged(repo, fork=True)
        result = self.run(repo)
        assert "SKIPPED remote branch: fork PR" in result.output
        assert repo.git("ls-remote", "--heads", "origin", "feat/x") != ""

    def test_a_failed_linked_issue_update_sets_a_non_zero_exit(self, repo: Fixture) -> None:
        self.merged(repo)
        result = self.run(repo, issues=(["issue #42 not updated (see log)"], False))
        assert "FAILED linked issues: issue #42 not updated (see log)" in result.output
        assert "OK cleanup --all" in result.output
        assert result.exit_code == 1


class TestPackaging:
    def test_every_phase_script_is_package_data(self) -> None:
        """An editable install finds any file; a wheel ships only what package-data names."""
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        globs = data["tool"]["setuptools"]["package-data"]["sova.git"]
        scripts = sorted(p.relative_to(REPO_ROOT / "sova" / "git").as_posix() for p in SCRIPTS.glob("*"))
        assert scripts == ["scripts/dropped-file-check.sh", "scripts/revert-audit.sh", "scripts/revert-gate.sh"]
        assert all(any(fnmatch(s, g) for g in globs) for s in scripts)
        assert all((files("sova.git") / s).is_file() for s in scripts)


@pytest.mark.usefixtures("no_cli_provider_init", "gh_project_env")
class TestFailureLogs:
    """`sova pr wait-ci --failure-logs`: the project's hook when executable and it prints text, else the logs."""

    def run(self, root: Path, logs: str = "") -> tuple[object, AsyncMock]:
        from sova.git.pr import CheckConclusion, CheckStatus, CICheck

        failed = [CICheck("test", CheckStatus.COMPLETED, CheckConclusion.FAILURE, "https://x/actions/runs/9/job/1")]
        fetch = AsyncMock(return_value=logs)
        with (
            patch.object(pr_phases, "failed_checks", AsyncMock(return_value=failed)),
            patch("sova.git.pr.get_ci_failure_logs", fetch),
        ):
            return _invoke_pr(root, "wait-ci", "7", "--failure-logs"), fetch

    def hook(self, root: Path, body: str) -> None:
        (root / ".claude" / "scripts").mkdir(parents=True)
        _executable(root / ".claude" / "scripts" / "ci-failures.sh", f"#!/usr/bin/env bash\n{body}\n")

    def test_an_executable_hook_wins(self, tmp_path: Path) -> None:
        self.hook(tmp_path, 'echo "hook evidence for $1"')
        result, fetch = self.run(tmp_path, logs="actions log")
        assert result.output.strip().endswith("hook evidence for 7")
        fetch.assert_not_awaited()

    def test_a_hook_that_cannot_launch_falls_back_to_the_actions_logs(self, tmp_path: Path) -> None:
        self.hook(tmp_path, "exit 0")
        (tmp_path / ".claude" / "scripts" / "ci-failures.sh").write_text("#!/no/such/interpreter\n", encoding="utf-8")
        result, _fetch = self.run(tmp_path, logs="=== test (run 9) ===\nboom")
        assert "could not run" in result.output
        assert "boom" in result.output
        assert result.exit_code == 0

    def test_a_silent_hook_falls_back_to_the_actions_logs(self, tmp_path: Path) -> None:
        self.hook(tmp_path, "exit 0")
        result, _fetch = self.run(tmp_path, logs="=== test (run 9) ===\nboom")
        assert "boom" in result.output
        assert result.exit_code == 0

    def test_no_evidence_names_the_check_and_exits_non_zero(self, tmp_path: Path) -> None:
        result, _fetch = self.run(tmp_path)
        assert "test: https://x/actions/runs/9/job/1" in result.output
        assert result.output.strip().endswith("NO EVIDENCE: no failure text could be read")
        assert result.exit_code == 1
