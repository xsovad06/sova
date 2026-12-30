"""Tests for closing only the issues a merged PR closes (#1340).

Covers parse_issue_links() (sova/utils/gh.py), the `sova linked-issues` CLI that
/integrate-pr and /after-merge call, and the command text that tells them to.
handle_merged_pr_issues() itself is tested in tests/test_merge.py.
"""

from __future__ import annotations

import json
import re
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

from sova.cli.app import app
from sova.git.merge import MergedIssues, OpenedPrIssues
from sova.git.pr_phases import stray_closing_links
from sova.utils.gh import (
    IssueLinks,
    choose_pr_issue,
    parse_issue_links,
)
from sova.utils.shell import ShellResult

REPO_ROOT = Path(__file__).parent.parent
runner = CliRunner()


class TestChoosePrIssue:
    def test_primary_is_none_without_candidates(self) -> None:
        assert choose_pr_issue("nothing", "main").primary is None


class TestParseIssueLinks:
    def test_an_issue_both_closed_and_part_of_counts_as_closed(self) -> None:
        assert parse_issue_links("Part of #5\nCloses #5") == IssueLinks(closes=("5",), part_of=())

    def test_part_of_is_read_from_the_whole_body_without_an_issue_section(self) -> None:
        assert parse_issue_links("Some summary.\n\nPart of #7").part_of == ("7",)


def _invoke(*args: str) -> object:
    return runner.invoke(app, ["linked-issues", *args])


def _config(task_source: str = "github") -> MagicMock:
    cfg = MagicMock()
    cfg.github_repo = "o/r"
    cfg.github_user = "me"
    cfg.task_source.type = task_source
    cfg.integration.post_merge_state = "done"
    return cfg


def _patched(*, cfg: MagicMock | None = None, pr_state: str = "MERGED", **merge_patches: object) -> list:
    """Patch everything `sova linked-issues` reaches: config, gh auth, the PR-state check and merge helpers."""
    state_result = ShellResult(returncode=0, stdout=f"{pr_state}\n", stderr="")
    patches = [
        patch("sova.cli.commands.pr.load_config", return_value=cfg or _config()),
        patch("sova.git.worktree.get_primary_worktree_root", new_callable=AsyncMock, return_value=REPO_ROOT),
        patch("sova.utils.gh.resolve_gh_env", new_callable=AsyncMock, return_value={}),
        patch("sova.utils.shell.run", new_callable=AsyncMock, return_value=state_result),
        patch("sova.adapters.create_adapter", return_value=MagicMock()),
    ]
    patches += [patch(f"sova.git.merge.{name}", new=value) for name, value in merge_patches.items()]
    return patches


def _run_with(patches: list, *args: str) -> object:
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        return _invoke(*args)


@pytest.mark.usefixtures("no_cli_provider_init")
class TestLinkedIssuesCli:
    def test_prints_the_links_as_json(self) -> None:
        links = AsyncMock(return_value=IssueLinks(closes=("1340",), part_of=("1228",)))
        result = _run_with(_patched(read_issue_links=links), "1343")

        assert result.exit_code == 0
        assert json.loads(result.stdout) == {"closes": ["1340"], "part_of": ["1228"]}

    def test_apply_names_a_part_of_issue_it_left_open(self) -> None:
        handle = AsyncMock(return_value=MergedIssues(part_of=["7"]))
        result = _run_with(_patched(handle_merged_pr_issues=handle), "884", "--apply")

        assert result.exit_code == 0
        assert result.stdout.splitlines() == ["issue #7 left open (Part of): unchanged"]


@pytest.mark.usefixtures("no_cli_provider_init")
class TestLinkedIssuesMarkInReview:
    """`sova linked-issues <PR> --mark-in-review`, which /pr runs once the PR is open (#1281 follow-up)."""

    def test_with_nothing_linked_says_so(self) -> None:
        mark = AsyncMock(return_value=OpenedPrIssues())
        result = _run_with(_patched(pr_state="OPEN", mark_pr_issues_in_review=mark), "1389", "--mark-in-review")

        assert result.exit_code == 0
        assert "closes no issue" in result.stdout

    def test_exits_non_zero_when_an_issue_was_not_updated(self) -> None:
        mark = AsyncMock(return_value=OpenedPrIssues(moved=["1"], failed=["2"]))
        result = _run_with(_patched(pr_state="OPEN", mark_pr_issues_in_review=mark), "1389", "--mark-in-review")

        assert result.exit_code == 1
        assert "issue #2 not updated (see log)" in result.stdout

    def test_exits_non_zero_when_the_body_is_unreadable(self) -> None:
        mark = AsyncMock(return_value=None)
        result = _run_with(_patched(pr_state="OPEN", mark_pr_issues_in_review=mark), "1389", "--mark-in-review")
        assert result.exit_code == 1

    def test_reads_the_primary_checkout_config_from_a_worktree(self) -> None:
        """/pr runs in a worktree, which has no sova.db: its config would have no repo and the step would fail."""
        mark = AsyncMock(return_value=OpenedPrIssues())
        loader = MagicMock(return_value=_config())
        primary = AsyncMock(return_value=Path("/primary"))
        patches = [
            *_patched(pr_state="OPEN", mark_pr_issues_in_review=mark),
            patch("sova.cli.commands.pr.load_config", new=loader),
            patch("sova.git.worktree.get_primary_worktree_root", new=primary),
        ]
        result = _run_with(patches, "1389", "--mark-in-review")

        assert result.exit_code == 0
        loader.assert_called_once_with(Path("/primary"))


def _read(path: str) -> str:
    return (REPO_ROOT / path).read_text(encoding="utf-8")


_PHASE_6 = re.compile(r"### Phase 6:.*?### Phase 7:", re.DOTALL)


class TestCommandsCloseOnlyOnClosingKeywords:
    @pytest.mark.parametrize(
        "path", ["sova/commands/data/commands/integrate-pr.md", ".claude/commands/integrate-pr.md"]
    )
    def test_integrate_pr_phase_6_applies_the_cli(self, path: str) -> None:
        phase_6 = _PHASE_6.search(_read(path)).group(0)
        assert "sova linked-issues <PR_NUMBER> --apply" in phase_6

    @pytest.mark.parametrize(
        "path", ["sova/commands/data/commands/integrate-pr.md", ".claude/commands/integrate-pr.md"]
    )
    def test_integrate_pr_never_closes_an_issue_itself(self, path: str) -> None:
        assert "gh issue close" not in _read(path)

    @pytest.mark.parametrize(
        "path", ["sova/commands/data/commands/integrate-pr.md", ".claude/commands/integrate-pr.md"]
    )
    def test_integrate_pr_has_no_title_fallback(self, path: str) -> None:
        text = _read(path)
        assert "or title (`#N`)" not in text
        assert "a bare `#N` is a mention, not a link" in text

    @pytest.mark.parametrize(
        "path",
        [
            "sova/commands/data/commands/pr.md",
            ".claude/commands/pr.md",
            ".agents/skills/sova-pr/SKILL.md",
            "plugins/sova/commands/pr.md",
        ],
    )
    def test_pr_marks_the_linked_issues_in_review_after_creating_the_pr(self, path: str) -> None:
        step_11 = re.search(r"11\. \*\*Create or update PR\*\*.*?\n12\. ", _read(path), re.DOTALL).group(0)
        create = step_11.index("gh pr create")
        assert step_11.index('sova linked-issues "$PR_NUM" --mark-in-review') > create

    @pytest.mark.parametrize(
        "path",
        [
            "sova/commands/data/commands/pr.md",
            ".claude/commands/pr.md",
            ".agents/skills/sova-pr/SKILL.md",
            "plugins/sova/commands/pr.md",
        ],
    )
    def test_pr_looks_the_pr_up_in_the_configured_repository(self, path: str) -> None:
        step_11 = re.search(r"11\. \*\*Create or update PR\*\*.*?\n12\. ", _read(path), re.DOTALL).group(0)
        assert '--repo "$REPO"' in step_11
        assert 'sova config get github_repo --project "$PRIMARY"' in step_11
        assert 'test -n "$REPO"' in step_11

    @pytest.mark.parametrize(
        "path",
        [
            "sova/commands/data/commands/pr.md",
            ".claude/commands/pr.md",
            ".agents/skills/sova-pr/SKILL.md",
            "plugins/sova/commands/pr.md",
        ],
    )
    def test_pr_stops_before_marking_issues_when_create_or_edit_fails(self, path: str) -> None:
        step_11 = re.search(r"11\. \*\*Create or update PR\*\*.*?\n12\. ", _read(path), re.DOTALL).group(0)
        for verb in ("create", "edit"):
            line = step_11[step_11.index(f"gh pr {verb}") :].split("\n\n")[0]
            assert f"PR {verb} failed: STOP" in line

    @pytest.mark.parametrize("path", ["sova/commands/data/commands/after-merge.md", ".claude/commands/after-merge.md"])
    def test_after_merge_applies_the_cli(self, path: str) -> None:
        text = _read(path)
        assert "sova linked-issues <PR_NUMBER> --apply" in text
        assert "gh issue close" not in text

    @pytest.mark.parametrize(
        "path",
        [
            "sova/commands/data/commands/after-merge.md",
            ".claude/commands/after-merge.md",
            ".agents/skills/sova-after-merge/SKILL.md",
        ],
    )
    def test_after_merge_leaves_label_removal_to_the_cli(self, path: str) -> None:
        """#1425: `sova linked-issues --apply` is the one place that clears workflow labels after a merge."""
        text = _read(path)
        assert "--remove-label" not in text
        assert "gh issue edit" not in text
        assert "2>/dev/null || true" not in text

    @pytest.mark.parametrize(
        "path",
        [
            "sova/commands/data/commands/integrate-pr.md",
            ".claude/commands/integrate-pr.md",
            "sova/commands/data/commands/after-merge.md",
            ".claude/commands/after-merge.md",
        ],
    )
    def test_a_part_of_issue_is_left_unchanged(self, path: str) -> None:
        """#1418: a `Part of #N` issue gets no comment and no label change, so no command may say otherwise."""
        text = _read(path)
        part_of_lines = [line for line in text.splitlines() if "Part of #N" in line]
        assert part_of_lines
        assert any("no comment and no label change" in line for line in part_of_lines)
        for line in part_of_lines:
            assert "--remove-label" not in line
            assert "gh issue comment" not in line
        assert "gh issue comment" not in text
        assert "sova-part-of" not in text

    @pytest.mark.parametrize(
        "path",
        [
            "sova/commands/data/commands/integrate-pr.md",
            ".claude/commands/integrate-pr.md",
            ".agents/skills/sova-integrate-pr/SKILL.md",
        ],
    )
    def test_integrate_pr_runs_no_re_judge_before_merging(self, path: str) -> None:
        text = _read(path)
        assert "refresh-pr-body" not in text
        assert "--only-if-unparseable" not in text


class TestPrCommandStopsOnStrayClosingReference:
    """/pr step 9 (`sova pr check-text`) stops a body that would close any issue but its own (#1354)."""

    def test_pr_1351_body_is_stopped(self) -> None:
        body = '## Review guidance\n- "does not close #12" still closes #12.\n\n## Issue\n\nCloses #1340\n'
        assert stray_closing_links(body, "1340") == ["12"]
