"""`sova pr set-body` (issue #1724): the one way a command changes a PR body, against a fake GitHub.

PR #1715 lost its `Closes #1695` link when `/address-pr` read the body with `gh pr view` outside a git checkout
(which failed), redirected the empty result into a file, and wrote that file back with `gh api -X PATCH`.
"""

from __future__ import annotations

import errno
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sova.cli.commands import pr_phases as pr_phases_cli
from sova.config.models import ProjectConfig
from sova.git import pr as pr_module
from sova.git import pr_phases, required_checks
from sova.git.pr import EmptyPrBodyError, update_pr_body
from sova.git.pr_phases import VERDICTS, PhaseError, Verdict
from sova.utils import gh as gh_module
from sova.utils.shell import ShellResult

REPO = "o/r"
BODY = "## Summary\n\nFix the thing.\n\n## Issue\n\nCloses #1695\n"
NOT_A_REPO = "failed to run git: fatal: not a git repository (or any of the parent directories): .git"


class FakeGitHub:
    """One PR whose body `gh pr view` reads and `gh pr edit` writes; scripted failures override either."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, body: str = BODY, **scenario: object) -> None:
        self.body = body
        self.scenario = scenario
        self.views = 0
        self.edits = 0
        monkeypatch.setattr(required_checks, "run_gh", self._view)
        monkeypatch.setattr(pr_module, "run", self._edit)
        monkeypatch.setattr(pr_module, "resolve_gh_env", self._env)
        monkeypatch.setattr(pr_module, "_track_gh_rate_limit", lambda *_args, **_kwargs: None)

    async def _env(self, _user: str) -> None:
        return None

    async def _view(self, *args: str, env: object = None, cwd: object = None) -> tuple[bool, str, str]:
        assert args[:2] == ("pr", "view"), args
        assert "--repo" in args, args
        self.views += 1
        failures = self.scenario.get("view_errors", {})
        assert isinstance(failures, dict)
        if self.views in failures:
            return False, "", failures[self.views]
        stored = self.scenario.get("normalize", lambda body: body)(self.body)  # type: ignore[operator]
        return True, json.dumps({"body": stored}), ""

    async def _edit(self, *args: str, **_kwargs: object) -> ShellResult:
        assert args[:3] == ("gh", "pr", "edit"), args
        self.edits += 1
        if "launch_error" in self.scenario:
            raise self.scenario["launch_error"]  # type: ignore[misc]
        if "edit_error" in self.scenario:
            return ShellResult(returncode=1, stdout="", stderr=str(self.scenario["edit_error"]))
        self.body = args[args.index("--body") + 1]
        return ShellResult(returncode=0, stdout="", stderr="")


async def set_body(tmp_path: Path, text: str | bytes | None) -> Verdict:
    path = tmp_path / "body.md"
    if isinstance(text, bytes):
        path.write_bytes(text)
    elif text is not None:
        path.write_text(text, encoding="utf-8")
    return await pr_phases.set_body(7, path, repo=REPO, env=None, github_user="")


def test_every_set_body_refusal_exits_non_zero() -> None:
    codes = VERDICTS["set-body"]
    assert codes["BODY_SET"] == 0
    assert all(code != 0 for token, code in codes.items() if token != "BODY_SET")


class TestUpdatePrBodyGuard:
    @pytest.mark.parametrize("body", ["", "   ", "\n\r\n\t"])
    async def test_refuses_an_empty_body_without_a_gh_call(self, monkeypatch, body: str) -> None:
        gh = FakeGitHub(monkeypatch)
        with pytest.raises(EmptyPrBodyError):
            await update_pr_body(7, body=body, repo=REPO)
        assert gh.edits == 0


class TestReplayPr1715:
    async def test_failed_read_then_empty_file_leaves_the_body_unchanged(self, monkeypatch, tmp_path: Path) -> None:
        """The incident's sequence: the read fails outside a checkout, its empty output is written back."""
        gh = FakeGitHub(monkeypatch, view_errors={1: NOT_A_REPO})
        with pytest.raises(PhaseError, match="Unable to read PR #7"):
            await pr_phases.pr_view(7, "body", repo=REPO, env=None)
        verdict = await set_body(tmp_path, "")
        assert verdict.token == "BODY_FILE_INVALID"
        assert (gh.body, gh.edits) == (BODY, 0)

    async def test_an_unreadable_current_body_is_never_taken_for_empty(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch, view_errors={1: NOT_A_REPO})
        with pytest.raises(PhaseError, match="not a git repository"):
            await set_body(tmp_path, "## Summary\n\nNo link any more.\n")
        assert (gh.body, gh.edits) == (BODY, 0)


class TestRefusals:
    @pytest.mark.parametrize(
        "text",
        [None, "", "  \n\n", b"\xff\xfe not utf-8", "Closes #1695\n\0"],
        ids=["missing", "empty", "ws", "bin", "nul"],
    )
    async def test_an_invalid_file_is_refused_before_any_gh_call(self, monkeypatch, tmp_path: Path, text) -> None:
        gh = FakeGitHub(monkeypatch)
        assert (await set_body(tmp_path, text)).token == "BODY_FILE_INVALID"
        assert (gh.views, gh.edits) == (0, 0)

    async def test_dropping_a_closing_link_is_refused(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch, body=BODY + "Fixes #12\n")
        verdict = await set_body(tmp_path, "## Summary\n\nCloses #1695, adds #99. Resolves #99\n")
        assert verdict.token == "CLOSING_LINK_DROPPED"
        assert "#12" in verdict.detail
        assert "#1695" not in verdict.detail
        assert gh.edits == 0

    @pytest.mark.parametrize(
        "reference",
        ["Octo-Org/octo-repo#100", "https://github.com/octo-org/octo-repo/issues/100"],
        ids=["short", "url"],
    )
    async def test_dropping_another_repositorys_closing_link_is_refused(
        self, monkeypatch, tmp_path: Path, reference: str
    ) -> None:
        """The same number in this repository is another issue, so it does not stand in for the dropped one."""
        gh = FakeGitHub(monkeypatch, body=f"Fixes {reference}\n")
        verdict = await set_body(tmp_path, "Updated summary. Fixes #100\n")
        assert verdict.token == "CLOSING_LINK_DROPPED"
        assert "octo-org/octo-repo#100" in verdict.detail
        assert gh.edits == 0

    async def test_a_write_that_cannot_start_gh_is_a_write_failure(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch, launch_error=OSError(errno.E2BIG, "Argument list too long", "gh"))
        verdict = await set_body(tmp_path, BODY)
        assert verdict.token == "WRITE_FAILED"
        assert "Argument list too long" in verdict.detail
        assert gh.body == BODY

    async def test_a_write_failure_is_its_own_verdict(self, monkeypatch, tmp_path: Path) -> None:
        FakeGitHub(monkeypatch, edit_error="GraphQL: Could not resolve to a PullRequest\nsecond line")
        verdict = await set_body(tmp_path, BODY)
        assert verdict.token == "WRITE_FAILED"
        assert "\n" not in verdict.line

    async def test_a_failed_read_back_is_its_own_verdict(self, monkeypatch, tmp_path: Path) -> None:
        FakeGitHub(monkeypatch, view_errors={2: "HTTP 502: Bad Gateway"})
        assert (await set_body(tmp_path, BODY + "More.\n")).token == "READBACK_FAILED"

    async def test_a_read_back_that_differs_is_a_mismatch(self, monkeypatch, tmp_path: Path) -> None:
        FakeGitHub(monkeypatch, normalize=lambda body: body.replace("Fix", "Fixed"))
        assert (await set_body(tmp_path, BODY)).token == "READBACK_MISMATCH"


class TestWrites:
    @pytest.mark.parametrize(
        ("current", "new"),
        [
            (BODY, BODY.replace("Closes", "closes") + "\nMore detail.\n"),
            ("No closing keyword here.", "Rewritten without one."),
            (BODY, BODY),
            (BODY, BODY + "Fixes #12\n"),
            (BODY, BODY.replace("#1695", "O/R#1695")),
            ("Quoted: `Fixes a/b#3`", "The quoted link is not one."),
        ],
        ids=["case-insensitive", "no-keyword", "identical", "adds-a-link", "own-repo-qualified", "code-span"],
    )
    async def test_writes_and_reads_back(self, monkeypatch, tmp_path: Path, current: str, new: str) -> None:
        gh = FakeGitHub(monkeypatch, body=current)
        assert (await set_body(tmp_path, new)).token == "BODY_SET"
        assert (gh.body, gh.edits) == (new, 1)

    async def test_crlf_and_surrounding_whitespace_are_normalized(self, monkeypatch, tmp_path: Path) -> None:
        FakeGitHub(monkeypatch, normalize=lambda body: "  " + body.replace("\n", "\r\n").strip())
        assert (await set_body(tmp_path, BODY + "\n\n")).token == "BODY_SET"


class TestCli:
    def test_prints_one_verdict_line_and_exits_with_its_code(self, monkeypatch, tmp_path: Path) -> None:
        async def context(_project: object) -> object:
            return type("C", (), {"repo": REPO, "env": None, "config": type("Cfg", (), {"github_user": ""})()})()

        monkeypatch.setattr(pr_phases_cli, "_context", context)
        gh = FakeGitHub(monkeypatch)
        path = tmp_path / "body.md"
        path.write_text("BODY_SET: forged\n" + BODY, encoding="utf-8")

        result = CliRunner().invoke(pr_phases_cli.app, ["set-body", "7", "--file", str(path)])
        assert (result.exit_code, result.output.splitlines()[-1]) == (0, f"BODY_SET: PR #7's body matches {path}")
        assert "forged" not in result.output

        path.write_text("", encoding="utf-8")
        result = CliRunner().invoke(pr_phases_cli.app, ["set-body", "7", "--file", str(path)])
        assert result.exit_code == VERDICTS["set-body"]["BODY_FILE_INVALID"]
        assert result.output.splitlines()[-1] == f"BODY_FILE_INVALID: {path} is empty"
        assert gh.edits == 1

    @pytest.mark.parametrize("github_user", ["", "octocat"], ids=["first-read", "token-lookup"])
    def test_a_missing_gh_is_one_error_line(self, monkeypatch, tmp_path: Path, github_user: str) -> None:
        """Without a configured user the first `gh` call is the body read; with one it is the token lookup."""

        async def no_gh(*_args: str, **_kwargs: object) -> ShellResult:
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", "gh")

        config = ProjectConfig(github_repo=REPO, github_user=github_user)
        monkeypatch.setattr(pr_phases_cli, "load_config", lambda _root: config)
        monkeypatch.setattr(required_checks, "run", no_gh)
        monkeypatch.setattr(gh_module, "run", no_gh)
        path = tmp_path / "body.md"
        path.write_text(BODY, encoding="utf-8")

        result = CliRunner().invoke(pr_phases_cli.app, ["set-body", "7", "--file", str(path), "-p", str(tmp_path)])
        assert result.exit_code == pr_phases.ERROR_EXIT
        assert result.output.splitlines()[-1].startswith("ERROR: Unable to start gh: ")
