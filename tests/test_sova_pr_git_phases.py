"""`sova pr` phases that run git for real (issue #1337): the revert gate and audit scripts, check-text, post-merge.

The gate and audit tests drive every verdict token of the packaged scripts against a fixture repository with a
bare `origin`, a guard on `origin/main` that flags a deleted file, and a fake `gh` serving the PR's metadata.
"""

from __future__ import annotations

import os
import stat
import subprocess
import tomllib
from fnmatch import fnmatch
from importlib.resources import files
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from typer.testing import CliRunner

from sova.cli.app import app
from sova.git import pr_phases
from sova.git.worktree import GCResult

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
DEAD_GUARD = "#!/usr/bin/env bash\n# Mentions SILENT_REVERT_RANGE but passes anything.\nexit 0\n"
FAKE_GH = """#!/usr/bin/env bash
[ -z "${FAKE_GH_FAIL:-}" ] || { echo "HTTP 502" >&2; exit 1; }
echo "$1 $2 as ${GH_TOKEN:-nobody}" >> "${FAKE_GH_LOG:-/dev/null}"
case "$1 $2" in
"auth token") echo "token-for-$4" ;;
"repo view") echo "$FAKE_ALLOWED" ;;
"pr view")
  case "$*" in
  *baseRefName*) echo "$FAKE_BASE" ;;
  *headRefOid*) echo "$FAKE_HEAD" ;;
  *title*) echo "feat(x): add things" ;;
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


class Fixture:
    """A primary clone of a bare origin whose main carries a live and a dead guard; `gh` and `python3` are fakes."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        for key, value in {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_SYSTEM": os.devnull,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
            "FAKE_BASE": "main",
            "FAKE_ALLOWED": "true true true",
        }.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("SOVA_GITHUB_REPO", "o/r")
        monkeypatch.setenv("SOVA_GITHUB_USER", GH_USER)
        self.gh_log = tmp_path / "gh.log"
        monkeypatch.setenv("FAKE_GH_LOG", str(self.gh_log))
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        _executable(bin_dir / "gh", FAKE_GH)
        # The CLI hands the gate its loaded merge_method ("auto" here), so FAKE_ALLOWED decides the replay.
        _executable(bin_dir / "python3", "#!/usr/bin/env bash\nexit 1\n")
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(tmp_path / "origin.git")], check=True)
        self.dir = tmp_path / "primary"
        subprocess.run(
            ["git", "clone", "-q", str(tmp_path / "origin.git"), str(self.dir)], check=True, capture_output=True
        )
        self.git("checkout", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.com")
        self.write("a.txt", "one\ntwo\n")
        self.write("keep.txt", "keep\n")
        (self.dir / "invariants").mkdir()
        _executable(self.dir / "invariants" / "silent-revert-guard.sh", LIVE_GUARD)
        _executable(self.dir / "invariants" / "dead.sh", DEAD_GUARD)
        self.commit("chore(core): base")
        self.git("push", "-q", "origin", "main")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", *args], cwd=self.dir, check=True, capture_output=True, text=True).stdout.strip()

    def write(self, name: str, text: str) -> None:
        (self.dir / name).write_text(text, encoding="utf-8")

    def commit(self, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")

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
            ({"change": "edit", "moved_base": True, "FAKE_ALLOWED": "true false false"}, "GATE_REPLAY_CONFLICT"),
            ({"change": "add", "FAKE_BASE": ""}, "GATE_ERROR"),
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
