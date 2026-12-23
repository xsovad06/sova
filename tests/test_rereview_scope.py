"""Issue #1736: a re-review judges only what changed, a claimed fix names a changed file, and one final fix pass."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from sova.adapters.review_threads import ReviewFinding as ThreadFinding
from sova.adapters.review_threads import claim_fingerprint, claim_pending_reason, followup_fingerprint
from sova.config.models import ProjectConfig
from sova.core.context import ExecutionContext
from sova.git.diff import (
    PatchChanges,
    PatchUnreadable,
    changed_diff_lines,
    compare_pr_patches,
    function_context_diff,
)
from sova.roles._review_comments import (
    CRITERIA_CATEGORY,
    UNCHANGED_CODE_PREFIX,
    UNVERIFIED_EVIDENCE_PREFIX,
    ReviewFinding,
    ReviewResult,
    lower_unchanged_findings,
)
from sova.roles._review_format import format_review_body
from sova.roles.reviewer import ReviewerRole, _review_next_action
from sova.utils.review_markers import (
    INCOMPLETE_REVIEW_CATEGORY,
    SOVA_INCOMPLETE_REVIEW_MARKER,
    SOVA_PARTIAL_REVIEW_MARKER,
    addressed_marker,
    cycle_marker,
    format_address_summary,
    leaves_diff_unread,
    parse_addressed_lines,
    parse_advisory_count,
)
from sova.work.state import (
    PRFacts,
    WorkItemState,
    build_pr_facts,
    final_fix_pass_limit,
    final_pass_accepted,
    resolve_next_action,
)
from sova.work.verdict import parse_review_history
from tests.process_fakes import git, init_git_project

_BODY = "\n".join(f"line {i}" for i in range(1, 61)) + "\n"


def _write(root: Path, text: str, name: str = "mod.py") -> None:
    (root / name).write_text(text, encoding="utf-8")


def _commit(root: Path, message: str) -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)
    return git(root, "rev-parse", "HEAD").strip()


def _edit(text: str, line: int, new: str) -> str:
    lines = text.splitlines(keepends=True)
    lines[line - 1] = new + "\n"
    return "".join(lines)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repo whose ``main`` holds mod.py, and a ``pr`` branch that changed line 5 of it."""
    root = init_git_project(tmp_path / "project")
    _write(root, _BODY)
    _commit(root, "base")
    git(root, "checkout", "-q", "-b", "pr")
    _write(root, _edit(_BODY, 5, "pr change"))
    _commit(root, "pr")
    # The reviewer and the address cycle take the merge base against the remote-tracking base branch.
    git(root, "update-ref", "refs/remotes/origin/main", "main")
    return root


class TestComparePrPatches:
    @pytest.mark.asyncio
    async def test_a_fix_marks_the_lines_it_changed(self, repo: Path) -> None:
        old = git(repo, "rev-parse", "HEAD").strip()
        _write(repo, _edit(_edit(_BODY, 5, "pr change"), 30, "fixed"))
        new = _commit(repo, "fix")

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert changes.files == {"mod.py"}
        assert changes.lines["mod.py"] == {30}
        assert changes.line_count == 2

    @pytest.mark.parametrize(("line", "near"), [(40, True), (41, False), (20, True), (19, False), (None, True)])
    def test_near_means_within_ten_lines(self, line: int | None, near: bool) -> None:
        assert _CHANGED.near_change("mod.py", line) is near
        assert _CHANGED.near_change("other.py", None) is False

    @pytest.mark.asyncio
    async def test_a_rebase_onto_a_moved_base_with_the_same_patch_changes_nothing(self, repo: Path) -> None:
        old = git(repo, "rev-parse", "HEAD").strip()
        git(repo, "checkout", "-q", "main")
        _write(repo, _edit(_BODY, 50, "main moved"))
        _write(repo, "other\n", "other.py")
        _commit(repo, "main moves")
        git(repo, "checkout", "-q", "pr")
        git(repo, "rebase", "-q", "main")
        new = git(repo, "rev-parse", "HEAD").strip()

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert changes.files == frozenset()
        assert changes.line_count == 0

    @pytest.mark.asyncio
    async def test_a_block_moved_within_its_file_is_a_change(self, repo: Path) -> None:
        def added_after(line: int) -> str:
            lines = _BODY.splitlines(keepends=True)
            return "".join([*lines[:line], "added\n", *lines[line:]])

        _write(repo, added_after(5))
        old = _commit(repo, "add it")
        _write(repo, added_after(50))
        new = _commit(repo, "move it")

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert (changes.files, changes.line_count) == ({"mod.py"}, 2)

    @pytest.mark.asyncio
    async def test_a_block_moved_by_a_rebase_is_a_change(self, repo: Path) -> None:
        def added_after(line: int) -> str:
            lines = _BODY.splitlines(keepends=True)
            return "".join([*lines[:line], "added\n", *lines[line:]])

        git(repo, "checkout", "-q", "-B", "pr", "main")
        _write(repo, added_after(5))
        old = _commit(repo, "add it")
        git(repo, "checkout", "-q", "main")
        _write(repo, "unrelated\n", "other.py")
        _commit(repo, "move the base")
        git(repo, "checkout", "-q", "-B", "pr", "main")
        _write(repo, added_after(50))
        new = _commit(repo, "add it elsewhere")

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert (changes.files, changes.line_count) == ({"mod.py"}, 2)

    @pytest.mark.parametrize(
        ("path", "near"),
        [
            ("sova/mod.py", True),
            ("./sova/mod.py", True),
            ("b/sova/mod.py", True),
            ("sova/mod.py:42", True),
            ("`sova/mod.py:42-50`", True),
            ("mod.py", True),
            ("od.py", False),
            ("", False),
        ],
    )
    def test_a_finding_path_is_matched_however_the_model_spelled_it(self, path: str, near: bool) -> None:
        changes = PatchChanges(files=frozenset({"sova/mod.py"}), lines={"sova/mod.py": frozenset({40})}, line_count=1)

        assert changes.near_change(path, 42) is near

    def test_a_finding_without_a_path_keeps_its_severity(self) -> None:
        findings = [_finding(file="")]

        lowered = lower_unchanged_findings(
            findings, PatchChanges(files=frozenset(), lines={}, line_count=0), revise_at=5, block_at=8
        )

        assert (lowered, findings[0].severity) == (0, 5)

    @pytest.mark.asyncio
    async def test_a_missing_commit_is_unreadable_not_unchanged(self, repo: Path) -> None:
        head = git(repo, "rev-parse", "HEAD").strip()

        changes = await compare_pr_patches(repo, "main", "0" * 40, head)

        assert isinstance(changes, PatchUnreadable)
        assert "not in the checkout" in changes.reason

    @pytest.mark.asyncio
    async def test_a_deleted_file_is_changed_and_counts_its_lines(self, repo: Path) -> None:
        old = git(repo, "rev-parse", "HEAD").strip()
        (repo / "mod.py").unlink()
        new = _commit(repo, "drop it")

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert (changes.files, changes.line_count) == ({"mod.py"}, 60)

    @pytest.mark.asyncio
    async def test_a_mode_change_is_a_changed_file(self, repo: Path) -> None:
        old = git(repo, "rev-parse", "HEAD").strip()
        git(repo, "update-index", "--chmod=+x", "mod.py")
        git(repo, "commit", "-q", "-m", "make it executable")

        changes = await compare_pr_patches(repo, "main", old, "HEAD")

        assert isinstance(changes, PatchChanges)
        assert (changes.files, changes.line_count) == ({"mod.py"}, 0)

    @pytest.mark.asyncio
    async def test_a_changed_binary_is_a_change_of_unknown_size(self, repo: Path) -> None:
        (repo / "a b.bin").write_bytes(b"\0one")
        old = _commit(repo, "add a binary")
        (repo / "a b.bin").write_bytes(b"\0two")
        new = _commit(repo, "change it")

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert (changes.files, changes.line_count) == ({"a b.bin"}, None)

    @pytest.mark.asyncio
    async def test_a_line_that_looks_like_a_diff_header_is_content(self, repo: Path) -> None:
        old = git(repo, "rev-parse", "HEAD").strip()
        _write(repo, "++ x\n-- y\n", "pr.patch")
        new = _commit(repo, "add a patch fixture")

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert (changes.files, changes.line_count) == ({"pr.patch"}, 2)

    @pytest.mark.asyncio
    async def test_function_context_needs_the_head_commit(self, repo: Path) -> None:
        head = git(repo, "rev-parse", "HEAD").strip()

        assert "line 1\n" in (await function_context_diff(repo, "main", head) or "")
        assert await function_context_diff(repo, "main", "f" * 40) is None
        git(repo, "mv", "mod.py", "renamed.py")
        assert "rename to renamed.py" in (await function_context_diff(repo, "main", _commit(repo, "rename")) or "")


def _finding(severity: int = 5, *, line: int | None = 40, category: str = "bug", file: str = "mod.py") -> ReviewFinding:
    return ReviewFinding(file=file, severity=severity, category=category, description="desc", line=line)


_MOD = frozenset({"mod.py"})
_CHANGED = PatchChanges(files=_MOD, lines={"mod.py": frozenset({30})}, line_count=2)


class TestRemovedLinesAreNear:
    @pytest.mark.asyncio
    async def test_a_finding_inside_a_deleted_file_is_near(self, repo: Path) -> None:
        old = git(repo, "rev-parse", "HEAD").strip()
        (repo / "mod.py").unlink()
        new = _commit(repo, "drop it")

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert changes.near_change("mod.py", 40)

    @pytest.mark.asyncio
    async def test_a_finding_citing_a_removed_block_by_its_old_number_is_near(self, repo: Path) -> None:
        old = git(repo, "rev-parse", "HEAD").strip()
        lines = _BODY.splitlines(keepends=True)
        _write(repo, _edit("".join([*lines[:10], *lines[50:]]), 5, "pr change"))
        new = _commit(repo, "remove a block")

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert changes.near_change("mod.py", 35)


class TestSubmodulePointer:
    @pytest.mark.asyncio
    async def test_a_moved_submodule_counts_even_when_git_is_told_to_ignore_submodules(self, repo: Path) -> None:
        first, second = git(repo, "rev-parse", "main").strip(), git(repo, "rev-parse", "pr").strip()
        git(repo, "config", "diff.ignoreSubmodules", "all")
        git(repo, "update-index", "--add", "--cacheinfo", f"160000,{first},sub")
        git(repo, "commit", "-q", "-m", "add sub")
        old = git(repo, "rev-parse", "HEAD").strip()
        git(repo, "update-index", "--cacheinfo", f"160000,{second},sub")
        git(repo, "commit", "-q", "-m", "move sub")
        new = git(repo, "rev-parse", "HEAD").strip()

        changes = await compare_pr_patches(repo, "main", old, new)

        assert isinstance(changes, PatchChanges)
        assert changes.files == frozenset({"sub"})
        assert changes.line_count is None


class TestChangedDiffLines:
    def test_context_does_not_count_but_position_does(self) -> None:
        header = "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n"
        narrow = header + "@@ -5,3 +5,3 @@\n a\n-return True\n+return False\n b\n"
        wide = header + "@@ -4,5 +4,5 @@ def allow():\n z\n a\n-return True\n+return False\n b\n c\n"
        moved = header + "@@ -25,3 +25,3 @@\n a\n-return True\n+return False\n b\n"

        assert changed_diff_lines(narrow) == changed_diff_lines(wide)
        assert changed_diff_lines(narrow) != changed_diff_lines(moved)


class TestLowerUnchangedFindings:
    def test_an_evidence_rejected_finding_starts_no_final_pass(self) -> None:
        rejected = _finding(severity=4)
        rejected.description = UNVERIFIED_EVIDENCE_PREFIX + rejected.description
        data = {"file": "mod.py", "severity": 4, "category": "bug", "description": rejected.description}

        assert ReviewResult(findings=[rejected]).fixable == []
        # A mixed review starts none either: the address cycle would be given the rejected finding too.
        assert ReviewResult(findings=[rejected, _finding(severity=3)]).fixable == []
        assert ReviewResult(findings=[_finding(severity=3)]).fixable == [_finding(severity=3)]
        # The category is model text: a rejected finding counts whatever it is filed under.
        filed = _finding(severity=4, category="protected-path")
        filed.description = rejected.description
        assert ReviewResult(findings=[filed, _finding(severity=3)]).fixable == []
        unfixable = {**data, "category": "protected-path"}
        advisory = {"file": "mod.py", "severity": 3, "category": "bug", "description": "desc"}
        assert "sova-review-advisory" not in format_review_body([unfixable, advisory], "ok", revise_at=5, block_at=7)
        real = {"file": "mod.py", "severity": 3, "category": "bug", "description": "desc"}
        body = format_review_body([data, real], "ok", revise_at=5, block_at=7, sha="bbbbbbb")
        assert "sova-review-advisory" not in body
        assert UNVERIFIED_EVIDENCE_PREFIX.strip() in body

    def test_a_blocking_finding_away_from_the_change_turns_advisory(self) -> None:
        far, near, other = _finding(line=41), _finding(line=40), _finding(file="b.py", line=None)

        lowered = lower_unchanged_findings([far, near, other], _CHANGED, revise_at=5, block_at=7)

        assert lowered == 2
        assert (far.severity, other.severity, near.severity) == (4, 4, 5)
        assert far.description.startswith(UNCHANGED_CODE_PREFIX)
        assert _verdict(ReviewResult(findings=[far, other])) == "APPROVE"

    @pytest.mark.parametrize("line", [None, 0])
    def test_a_finding_with_no_line_stays_when_its_file_changed(self, line: int | None) -> None:
        finding = _finding(line=line)

        assert lower_unchanged_findings([finding], _CHANGED, revise_at=5, block_at=7) == 0
        assert finding.severity == 5

    @pytest.mark.parametrize(
        "finding",
        [
            _finding(severity=7),
            _finding(category=CRITERIA_CATEGORY),
            _finding(category=INCOMPLETE_REVIEW_CATEGORY),
            _finding(category="protected-path"),
        ],
    )
    def test_exempt_findings_keep_their_severity(self, finding: ReviewFinding) -> None:
        before = finding.severity

        assert lower_unchanged_findings([finding], _CHANGED, revise_at=5, block_at=7) == 0
        assert finding.severity == before

    def test_an_unreadable_comparison_lowers_nothing(self) -> None:
        finding = _finding(line=55)

        assert lower_unchanged_findings([finding], PatchUnreadable("gone"), revise_at=5, block_at=7) == 0
        assert finding.severity == 5

    def test_an_identical_patch_lowers_every_non_exempt_blocker(self) -> None:
        findings = [_finding(line=5), _finding(line=None), _finding(severity=8)]
        unchanged = PatchChanges(files=frozenset(), lines={}, line_count=0)

        assert lower_unchanged_findings(findings, unchanged, revise_at=5, block_at=7) == 2
        assert [f.severity for f in findings] == [4, 4, 8]


def _verdict(review: ReviewResult) -> str:
    from sova.roles._review_comments import _verdict_label

    return _verdict_label(review.verdict_findings, revise_at=5, block_at=7)


def _ctx(root: Path, **review: object) -> ExecutionContext:
    config = ProjectConfig()
    config = config.model_copy(update={"review": config.review.model_copy(update=review)})
    return ExecutionContext(project_dir=root, config=config, adapter=AsyncMock(), issue_number="42", pr_number=7)


class TestReviewerRereviewScope:
    @pytest.mark.asyncio
    async def test_the_rereview_lowers_against_the_previous_reviewed_commit(self, repo: Path) -> None:
        old = git(repo, "rev-parse", "HEAD").strip()
        _write(repo, _edit(_edit(_BODY, 5, "pr change"), 30, "fixed"))
        new = _commit(repo, "fix")
        ctx = _ctx(repo, revise_severity=5)
        review = ReviewResult(findings=[_finding(line=55), _finding(line=31)])

        with patch.object(ReviewerRole, "_review_history", AsyncMock(return_value={"last_review_sha": old})):
            await ReviewerRole()._lower_unchanged(ctx, review, new)

        assert [f.severity for f in review.findings] == [4, 5]

    @pytest.mark.asyncio
    async def test_an_unknown_previous_commit_lowers_nothing(self, repo: Path) -> None:
        review = ReviewResult(findings=[_finding(line=55)])

        with patch.object(ReviewerRole, "_review_history", AsyncMock(side_effect=RuntimeError("gh down"))):
            await ReviewerRole()._lower_unchanged(_ctx(repo), review, git(repo, "rev-parse", "HEAD").strip())

        assert review.findings[0].severity == 5

    @pytest.mark.asyncio
    async def test_the_prompt_gets_function_context_only_when_safe(self, repo: Path) -> None:
        function = "def f():\n" + "".join(f"    v{i} = {i}\n" for i in range(1, 41))
        git(repo, "checkout", "-q", "main")
        _write(repo, function, "func.py")
        _commit(repo, "add f")
        git(repo, "update-ref", "refs/remotes/origin/main", "main")
        git(repo, "checkout", "-q", "pr")
        git(repo, "rebase", "-q", "main")
        _write(repo, function.replace("    v30 = 30\n", "    v30 = 31\n"), "func.py")
        head = _commit(repo, "change f")
        ctx = _ctx(repo)
        gh_diff = git(repo, "diff", "main", head) + "\n"
        role = ReviewerRole()

        wide = await role._prompt_diff(ctx, gh_diff, head)
        assert "     v2 = 2\n" in wide
        assert "     v2 = 2\n" not in gh_diff
        assert await role._prompt_diff(ctx, gh_diff, "f" * 40) == gh_diff
        for other in (gh_diff.replace("func.py", "elsewhere.py"), gh_diff.replace("v30 = 31", "v30 = 32")):
            assert await role._prompt_diff(ctx, other, head) == other
        with patch("sova.roles.reviewer._chunk_diff", side_effect=lambda d: [d] * (1 if d is gh_diff else 2)):
            assert await role._prompt_diff(ctx, gh_diff, head) is gh_diff

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("kind", "severity", "lowered_event"), [("first", 5, 0), ("rereview", 4, 1), ("panel", 5, 0)]
    )
    async def test_a_run_scopes_only_a_single_reviewer_rereview(
        self, repo: Path, kind: str, severity: int, lowered_event: int
    ) -> None:
        """Through ``execute()``: the findings of a first and a panel review stay as the model gave them, and every
        run is posted against the ``gh pr diff`` text, whatever the prompt showed."""
        old = git(repo, "rev-parse", "HEAD").strip()
        _write(repo, _edit(_edit(_BODY, 5, "pr change"), 30, "fixed"))
        head = _commit(repo, "fix")
        gh_diff = git(repo, "diff", "main", head) + "\n"
        ctx = _ctx(repo, revise_severity=5, final_fix_pass=False)
        ctx.issue_number = ""
        ctx.config.review.panel.enabled = kind == "panel"
        run_review = AsyncMock(return_value=ReviewResult(findings=[_finding(line=55)], summary="s"))
        post = AsyncMock(return_value=True)
        history = AsyncMock(return_value={"last_review_sha": old})

        with (
            patch.object(ReviewerRole, "_is_rereview", AsyncMock(return_value=kind != "first")),
            patch.object(ReviewerRole, "_review_history", history),
            patch.object(ReviewerRole, "_prompt_diff", AsyncMock(return_value="wide diff")),
            patch.object(ReviewerRole, "_load_declined_findings", AsyncMock(return_value=[])),
            patch.object(ReviewerRole, "_load_addressed_findings", AsyncMock(return_value=[])),
            patch.object(ReviewerRole, "_resolve_task", AsyncMock(return_value=AsyncMock())),
            patch.object(ReviewerRole, "_discover_pr", AsyncMock(return_value=("", head))),
            patch.object(ReviewerRole, "_run_review", run_review),
            patch.object(ReviewerRole, "_record_review_costs", AsyncMock()),
            patch.object(ReviewerRole, "_post_review", post),
            patch.object(ReviewerRole, "_write_verdict_label", AsyncMock()),
            patch.object(ReviewerRole, "_write_handoff", AsyncMock()),
            patch("sova.roles.reviewer.get_pr_diff", AsyncMock(return_value=gh_diff)),
            patch("sova.roles.reviewer.get_pr_files", AsyncMock(return_value=["mod.py"])),
            patch("sova.roles.reviewer.log") as log,
        ):
            await ReviewerRole().execute(ctx)

        _, posted, placed_from = post.await_args.args
        assert [f.severity for f in posted.findings] == [severity]
        assert placed_from == gh_diff
        assert run_review.await_args.args[2] == (gh_diff if kind == "panel" else "wide diff")
        events = [
            c.kwargs["count"] for c in log.info.call_args_list if c.args[0] == "reviewer.unchanged_findings_lowered"
        ]
        assert events == [1] * lowered_event


def _thread_finding() -> ThreadFinding:
    return ThreadFinding(
        ref="thread:T1", kind="thread", author="rev", author_is_bot=False, body="bug here", path="sova/a.py", line=3
    )


class TestClaimedFixNamesAChangedFile:
    @pytest.mark.parametrize(
        ("status", "evidence", "cycle_files", "pending"),
        [
            ("fixed", "sova/b.py:3 now checks it", frozenset({"sova/a.py"}), True),
            ("fixed", "sova/a.py:3 now checks it", frozenset({"sova/a.py"}), False),
            ("fixed", "sova/gone.py:3 checks it", frozenset({"sova/a.py"}), True),
            ("fixed", "sova/b.py:3 now checks it", None, False),
            ("fixed", "/home/u/wt/sova/a.py:3 now checks it", frozenset({"sova/a.py"}), False),
            ("fixed", "/home/u/wt/sova/b.py:3 now checks it", frozenset({"sova/a.py"}), True),
            ("fixed", "tests/test_x.py::test_bug passes", frozenset({"sova/a.py"}), False),
            ("fixed", "sova/b.py:3 checks it; tests/test_x.py::test_bug", frozenset({"tests/test_x.py"}), False),
            ("fixed", "sova/b/__init__.py exports it", frozenset({"sova/c/__init__.py"}), True),
            ("fixed", "`resp.json()` is guarded, see ::test_bug", frozenset({"sova/a.py"}), False),
            ("fixed", "::test_bug passes at 1a2b3c4d", frozenset({"sova/a.py"}), False),
            ("already_fixed", "sova/b.py:3 already checks it", frozenset({"sova/a.py"}), False),
        ],
    )
    def test_rule(self, status: str, evidence: str, cycle_files: frozenset[str] | None, pending: bool) -> None:
        finding = _thread_finding()

        why = claim_pending_reason(
            finding,
            status=status,
            evidence=evidence,
            fingerprint=claim_fingerprint(finding),
            followup=followup_fingerprint(finding),
            cycle_files=cycle_files,
        )

        assert bool(why) is pending
        if pending:
            assert why == "the cited file did not change in this cycle: re-assess"


_LOGIN = "sova-bot"


def _review(body: str, at: str, author: str = _LOGIN) -> dict:
    return {"state": "COMMENTED", "body": body, "submitted_at": at, "author": author}


_APPROVE = "<!-- sova-review: approve sha=aaaaaaa -->\n<!-- sova-review-advisory: 2 -->"
_SUMMARY = format_address_summary([], head_sha="bbbbbbb", pass_lines=12)


class TestMarkers:
    @pytest.mark.parametrize("marker", [SOVA_PARTIAL_REVIEW_MARKER, SOVA_INCOMPLETE_REVIEW_MARKER])
    def test_only_a_leading_marker_says_the_diff_was_left_unread(self, marker: str) -> None:
        verdict = "<!-- sova-review: approve sha=bbbbbbb -->"

        assert leaves_diff_unread(f"{verdict}\n{marker}\n\n## Review: APPROVE")
        assert not leaves_diff_unread(f"{verdict}\n\n## Review: APPROVE\n\nThe {marker} marker")

    def test_a_marker_quoted_in_the_body_states_no_size_and_no_advisory_count(self) -> None:
        quoted = "\n\n## Address Review: Round 1\n\n<!-- sova-addressed-lines: 0 -->"
        review = "<!-- sova-review: approve sha=aaaaaaa -->\n\n## Review: APPROVE\n\n<!-- sova-review-advisory: 2 -->"

        assert parse_addressed_lines(addressed_marker("bbbbbbb") + quoted) is None
        assert parse_advisory_count(review) == 0

    def test_a_partial_review_is_not_taken_as_reviewed(self) -> None:
        findings = [
            {"file": "a.py", "line": 1, "severity": 6, "category": "bug", "description": "broken"},
            {"file": "b.py", "line": 1, "severity": 5, "category": INCOMPLETE_REVIEW_CATEGORY, "description": "gap"},
        ]
        body = format_review_body(findings, "s", sha="a" * 40, revise_at=5, block_at=8)
        history = [_review(body, "2026-01-01"), _review(_SUMMARY, "2026-01-02")]

        assert parse_review_history(history, trusted_login=_LOGIN)["last_review_sha"] is None

    def test_an_addressed_marker_states_its_size_only_when_known(self) -> None:
        marker = addressed_marker("bbbbbbb", 12)
        assert marker == "<!-- sova-addressed: sha=bbbbbbb -->\n<!-- sova-addressed-lines: 12 -->"
        # A SOVA that predates the size marker must still count the round.
        assert re.match(r"<!--\s*sova-addressed(?:\s*:\s*sha=([0-9a-f]{7,40}))?\s*-->", marker)
        assert addressed_marker("bbbbbbb", None) == "<!-- sova-addressed: sha=bbbbbbb -->"
        assert addressed_marker(None, 12) == "<!-- sova-addressed -->"
        assert parse_addressed_lines(_SUMMARY) == 12
        assert parse_addressed_lines("<!-- sova-addressed: sha=bbbbbbb -->") is None

    def test_an_approval_with_advisory_findings_carries_the_count(self) -> None:
        advisory = {"file": "a.py", "severity": 2, "category": "bug", "description": "d"}
        protected = {"file": ".github/x", "severity": 1, "category": "protected-path", "description": "p"}

        assert "<!-- sova-review-advisory: 1 -->" in format_review_body([advisory, protected], "s", revise_at=5)
        assert "sova-review-advisory" not in format_review_body([protected], "s", revise_at=5)
        assert "sova-review-advisory" not in format_review_body([{**advisory, "severity": 6}], "s", revise_at=5)

    def test_history_keeps_the_reviewed_sha_and_the_final_pass_after_an_address_cycle(self) -> None:
        parsed = parse_review_history(
            [_review(_APPROVE, "2026-01-01"), _review(_SUMMARY, "2026-01-02")], trusted_login=_LOGIN
        )

        assert parsed["verdict"] == "addressed"
        assert parsed["last_review_sha"] == "aaaaaaa"
        assert (
            parsed["addressed_after"],
            parsed["advisory_count"],
            parsed["addressed_lines"],
            parsed["addressed_sha"],
        ) == ("approve", 2, 12, "bbbbbbb")
        assert parsed["final_pass_used"] is True
        plain = "<!-- sova-review: approve sha=aaaaaaa -->"
        after_plain = parse_review_history(
            [_review(plain, "2026-01-01"), _review(_SUMMARY, "2026-01-02")], trusted_login=_LOGIN
        )
        assert (after_plain["advisory_count"], after_plain["final_pass_used"]) == (0, False)

    def test_an_old_marker_parses_as_before_and_another_login_is_ignored(self) -> None:
        old = "<!-- sova-addressed: sha=bbbbbbb -->"
        reviews = [_review(_APPROVE, "2026-01-01"), _review(old, "2026-01-02"), _review(_SUMMARY, "2026-01-03", "x")]

        parsed = parse_review_history(reviews, trusted_login=_LOGIN)

        assert (parsed["verdict"], parsed["address_cycles"], parsed["addressed_lines"]) == ("addressed", 1, None)
        approval = parse_review_history([_review(_APPROVE, "2026-01-01")], trusted_login=_LOGIN)
        assert (approval["advisory_count"], approval["final_pass_used"]) == (2, False)

    def test_every_cycle_since_the_approval_counts_toward_the_size(self) -> None:
        reviews = [_review(_APPROVE, "2026-01-01"), _review(_SUMMARY, "2026-01-02")]
        second = _review(format_address_summary([], head_sha="ccccccc", pass_lines=5), "2026-01-03")
        unknown = _review(format_address_summary([], head_sha="ddddddd"), "2026-01-04")

        both = parse_review_history([*reviews, second], trusted_login=_LOGIN)
        assert (both["addressed_lines"], both["addressed_sha"]) == (17, "ccccccc")
        assert parse_review_history([*reviews, second, unknown], trusted_login=_LOGIN)["addressed_lines"] is None

    def test_an_incomplete_review_is_not_the_previously_reviewed_commit(self) -> None:
        incomplete = "<!-- sova-review: revise sha=ccccccc -->\n<!-- sova-review-incomplete -->"
        reviews = [_review(_APPROVE, "2026-01-01"), _review(incomplete, "2026-01-02")]

        assert parse_review_history(reviews, trusted_login=_LOGIN)["last_review_sha"] == "aaaaaaa"
        assert parse_review_history(reviews[1:], trusted_login=_LOGIN)["last_review_sha"] is None

    @pytest.mark.parametrize("verdict", ["revise", "block"])
    def test_a_standing_verdict_no_cycle_addressed_is_not_the_previously_reviewed_commit(self, verdict: str) -> None:
        """Re-running a review must not lower the standing verdict's own findings for sitting on its commit."""
        first = _review("<!-- sova-review: revise sha=aaaaaaa -->", "2026-01-01")
        standing = _review(f"<!-- sova-review: {verdict} sha=ccccccc -->", "2026-01-03")
        reviews = [first, _review(_SUMMARY, "2026-01-02"), standing]

        def last_sha(history: list[dict]) -> str | None:
            return parse_review_history(history, trusted_login=_LOGIN)["last_review_sha"]

        assert last_sha(reviews) == "aaaaaaa"
        assert last_sha([standing]) is None
        assert last_sha([*reviews, _review(_SUMMARY, "2026-01-04")]) == "ccccccc"


def _facts(**overrides: object) -> PRFacts:
    values: dict = {
        "running_agent": False,
        "pr_state": "OPEN",
        "is_draft": False,
        "mergeable": "MERGEABLE",
        "merge_state": "CLEAN",
        "ci_status": "passed",
        "head_sha": "bbbbbbb",
        "sova_verdict": "approve",
        "sova_verdict_sha": "bbbbbbb",
        "sova_verdict_addressed": False,
        "external_changes_requested": False,
        "thread_signal": "clear",
        "external_reviews_enabled": True,
        "address_cycles": 1,
        "max_address_cycles": 3,
        "final_fix_pass_max_lines": 30,
        "sova_advisory_count": 2,
    }
    values.update(overrides)
    return PRFacts(**values)


_PASS = {
    "sova_verdict": None,
    "sova_verdict_sha": None,
    "sova_verdict_addressed": True,
    "final_pass_used": True,
}


class TestFinalFixPassRouting:
    @pytest.mark.parametrize(
        ("overrides", "state", "action"),
        [
            ({}, WorkItemState.PR_SOVA_CHANGES, "address_review"),
            ({"sova_advisory_count": 0}, WorkItemState.PR_READY_TO_MERGE, "integrate"),
            ({"final_pass_used": True}, WorkItemState.PR_READY_TO_MERGE, "integrate"),
            ({"address_cycles": 3}, WorkItemState.PR_REVIEW_EXHAUSTED, "integrate"),
            # A pass on the last cycle would end exhausted, so none starts and the approval stands.
            ({"address_cycles": 2}, WorkItemState.PR_READY_TO_MERGE, "integrate"),
            ({"address_cycles": 2, "max_address_cycles": 0}, WorkItemState.PR_SOVA_CHANGES, "address_review"),
            ({**_PASS, "final_pass_accepted": True}, WorkItemState.PR_READY_TO_MERGE, "integrate"),
            (_PASS, WorkItemState.PR_REVIEW_ADDRESSED, "review_pr"),
            # The budget rule stays ahead: once a person's cycles spend the budget, it decides.
            (
                {**_PASS, "final_pass_accepted": True, "address_cycles": 3},
                WorkItemState.PR_REVIEW_EXHAUSTED,
                "integrate",
            ),
            ({**_PASS, "address_cycles": 3}, WorkItemState.PR_REVIEW_EXHAUSTED, "integrate"),
            ({"ci_status": "pending"}, WorkItemState.PR_CI_RUNNING, None),
            ({"is_draft": True}, WorkItemState.PR_DRAFT, None),
            ({"mergeable": "CONFLICTING"}, WorkItemState.PR_CONFLICTED, "rebase"),
            ({"thread_signal": "pending"}, WorkItemState.PR_EXTERNAL_CHANGES, "address_pr"),
            ({"external_changes_requested": True}, WorkItemState.PR_EXTERNAL_CHANGES, "address_pr"),
            ({"bot_rereview_pending": True}, WorkItemState.PR_AWAITING_BOT_REREVIEW, None),
            (
                {**_PASS, "final_pass_accepted": True, "bot_rereview_pending": True},
                WorkItemState.PR_AWAITING_BOT_REREVIEW,
                None,
            ),
        ],
    )
    def test_route(self, overrides: dict, state: WorkItemState, action: str | None) -> None:
        resolution = resolve_next_action(_facts(**overrides))

        assert (resolution.state, resolution.action_id) == (state, action)
        if state is WorkItemState.PR_READY_TO_MERGE:
            assert resolution.merge_blockers == ()

    @pytest.mark.parametrize(
        ("overrides", "state"),
        [({}, WorkItemState.PR_READY_TO_MERGE), (_PASS, WorkItemState.PR_REVIEW_ADDRESSED)],
    )
    def test_off_resolves_as_before(self, overrides: dict, state: WorkItemState) -> None:
        assert resolve_next_action(_facts(**overrides, final_fix_pass_max_lines=None)).state is state

    @pytest.mark.parametrize(
        ("approve", "lines", "head", "limit", "state"),
        [
            (_APPROVE, 12, "bbbbbbb", 12, WorkItemState.PR_READY_TO_MERGE),
            (_APPROVE, 13, "bbbbbbb", 12, WorkItemState.PR_REVIEW_ADDRESSED),
            (_APPROVE, 0, "bbbbbbb", 0, WorkItemState.PR_READY_TO_MERGE),
            (_APPROVE, None, "bbbbbbb", 12, WorkItemState.PR_REVIEW_ADDRESSED),
            # A later push, a cycle after a REVISE, one after an approval with nothing advisory, and the setting off.
            (_APPROVE, 12, "ccccccc", 12, WorkItemState.PR_REVIEW_ADDRESSED),
            (_APPROVE.replace("approve", "revise"), 12, "bbbbbbb", 12, WorkItemState.PR_REVIEW_ADDRESSED),
            (_APPROVE.split("\n")[0], 12, "bbbbbbb", 12, WorkItemState.PR_REVIEW_ADDRESSED),
            (_APPROVE, 12, "bbbbbbb", None, WorkItemState.PR_REVIEW_ADDRESSED),
        ],
    )
    def test_an_addressed_approval_routes_by_the_size_of_its_pass(
        self, approve: str, lines: int | None, head: str, limit: int | None, state: WorkItemState
    ) -> None:
        summary = format_address_summary([], head_sha="bbbbbbb", pass_lines=lines)
        history = parse_review_history(
            [_review(approve, "2026-01-01"), _review(summary, "2026-01-02")], trusted_login=_LOGIN
        )
        pr = {"head_sha": head, "ci_status": "passed", "mergeable": "MERGEABLE", "merge_state": "CLEAN"}

        facts = build_pr_facts(
            {**pr, "unresolved_threads": 0, "unresolved_human_threads": 0},
            history,
            external_reviews_enabled=False,
            max_address_cycles=3,
            final_fix_pass_max_lines=limit,
        )

        assert resolve_next_action(facts).state is state

    def test_the_limit_is_none_only_while_the_setting_is_off(self) -> None:
        config = ProjectConfig()
        assert final_fix_pass_limit(config) == 150
        config.review.final_fix_pass_max_lines = 0
        assert final_fix_pass_limit(config) == 0
        config.review.final_fix_pass = False
        assert final_fix_pass_limit(config) is None

    @pytest.mark.parametrize("sha", ["bbbbbbb", "ccccccc"])
    def test_the_integrate_gate_lets_a_final_pass_through(self, sha: str) -> None:
        from sova.git.pr import PRReviewData
        from sova.work.pr_state import resolve_head_verdict

        history = [_review(_APPROVE, "2026-01-01"), _review(_SUMMARY, "2026-01-02")]
        data = PRReviewData(thread_total=0, thread_resolved=0, head_sha=sha, review_history=history)

        verdict = resolve_head_verdict(data, pr_number=7, head_sha=sha, trusted_login=_LOGIN, handoffs=[])

        assert verdict == "none"


class TestReviewerFinalPass:
    def test_a_final_pass_sends_the_approval_to_one_address_cycle(self) -> None:
        review = ReviewResult(findings=[_finding(severity=2)])

        assert _review_next_action(review, []) == "approve"
        review.final_pass = True
        assert _review_next_action(review, []) == "address_review"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("history", "due"),
        [
            ({"final_pass_used": False, "address_cycles": 1}, True),
            ({"final_pass_used": True, "address_cycles": 1}, False),
            ({"final_pass_used": False, "address_cycles": 3}, False),
            (None, False),
        ],
    )
    async def test_due_once_and_within_the_budget(self, tmp_path: Path, history: dict | None, due: bool) -> None:
        ctx = _ctx(tmp_path, revise_severity=5)
        review = ReviewResult(findings=[_finding(severity=2)])

        with patch.object(ReviewerRole, "_review_history", AsyncMock(return_value=history)):
            assert await ReviewerRole()._final_pass_due(ctx, review) is due

    @pytest.mark.asyncio
    async def test_off_or_without_advisory_findings_no_pass(self, tmp_path: Path) -> None:
        history = AsyncMock(return_value={"final_pass_used": False, "address_cycles": 0})
        with patch.object(ReviewerRole, "_review_history", history):
            off = await ReviewerRole()._final_pass_due(
                _ctx(tmp_path, final_fix_pass=False), ReviewResult(findings=[_finding(severity=2)])
            )
            empty = await ReviewerRole()._final_pass_due(_ctx(tmp_path), ReviewResult())

        assert (off, empty) == (False, False)


class TestHandoffAfterFinalPass:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("lines", "head", "action"),
        # The last case: a CI fix pushed after the summary, so the head is no longer the pass's own.
        [(150, "bbbbbbb", "integrate"), (151, "bbbbbbb", "review"), (5, "ccccccc", "review")],
    )
    async def test_a_small_pass_hands_to_integrate(self, tmp_path: Path, lines: int, head: str, action: str) -> None:
        from sova.core.steps.handoff_to_reviewer import HandoffToReviewerStep

        ctx = _ctx(tmp_path)
        ctx.pipeline_variant = "address_review"
        summary = format_address_summary([], head_sha="bbbbbbb", pass_lines=lines)
        verdict = parse_review_history(
            [_review(_APPROVE, "2026-01-01"), _review(summary, "2026-01-02")], trusted_login=_LOGIN
        )
        write = AsyncMock()

        with (
            patch("sova.work.verdict.resolve_verdict_for_pr", AsyncMock(return_value=verdict)),
            patch("sova.work.pr_state.list_open_prs_with_state", _open_prs(ctx.pr_number, head_sha=head)),
            patch("sova.core.steps.handoff_to_reviewer.write_step_handoff", write),
        ):
            await HandoffToReviewerStep().execute(ctx)

        spec = write.await_args.args[1]
        assert [a.id for a in spec.actions] == [action]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("pr", "actions"),
        [
            ({"computed_state": "awaiting_bot_rereview"}, []),
            # Raised on the new head while CI ran: the resolver routes these elsewhere, so no Integrate.
            ({"computed_state": "changes_requested"}, ["review"]),
            ({"thread_total": 1}, ["review"]),
            ({"thread_total": None}, ["review"]),
            ({"ci_status": "pending"}, ["review"]),
            ({"number": 0}, ["review"]),
        ],
    )
    async def test_a_small_pass_offers_integrate_only_when_the_resolver_would(
        self, tmp_path: Path, pr: dict, actions: list[str]
    ) -> None:
        from sova.core.steps.handoff_to_reviewer import HandoffToReviewerStep

        ctx = _ctx(tmp_path)
        ctx.pipeline_variant = "address_review"
        summary = format_address_summary([], head_sha="bbbbbbb", pass_lines=5)
        verdict = parse_review_history(
            [_review(_APPROVE, "2026-01-01"), _review(summary, "2026-01-02")], trusted_login=_LOGIN
        )
        write = AsyncMock()

        with (
            patch("sova.work.verdict.resolve_verdict_for_pr", AsyncMock(return_value=verdict)),
            patch("sova.work.pr_state.list_open_prs_with_state", _open_prs(ctx.pr_number, **pr)),
            patch("sova.core.steps.handoff_to_reviewer.write_step_handoff", write),
        ):
            await HandoffToReviewerStep().execute(ctx)

        assert [a.id for a in write.await_args.args[1].actions] == actions

    def test_only_the_first_final_pass_skips_the_re_review(self) -> None:
        summary = format_address_summary([], head_sha="bbbbbbb", pass_lines=5)
        history = [
            _review(_APPROVE, "2026-01-01"),
            _review(summary, "2026-01-02"),
            _review(_APPROVE, "2026-01-03"),
            _review(summary, "2026-01-04"),
        ]

        first = parse_review_history(history[:2], trusted_login=_LOGIN)
        second = parse_review_history(history, trusted_login=_LOGIN)

        assert final_pass_accepted(first, head_sha="bbbbbbb", max_lines=150)
        assert not final_pass_accepted(second, head_sha="bbbbbbb", max_lines=150)


def _open_prs(pr_number: int, **fields: object) -> AsyncMock:
    """``list_open_prs_with_state()`` listing one green, mergeable PR; ``fields`` override it."""
    pr = {
        "number": pr_number,
        "head_sha": "bbbbbbb",
        "ci_status": "passed",
        "mergeable": "MERGEABLE",
        "merge_state": "CLEAN",
        "thread_total": 0,
        "thread_resolved": 0,
    }
    return AsyncMock(return_value=[{**pr, **fields}])


class TestCycleStart:
    def test_the_cycle_starts_at_the_newest_sova_marker_before_its_own_summary(self) -> None:
        from sova.adapters.review_threads import cycle_start_sha

        def rest(body: str, at: str, login: str = _LOGIN) -> dict:
            return {"user": {"login": login}, "body": body, "submitted_at": at}

        reviews = [
            rest("<!-- sova-review: revise sha=aaaaaaa -->", "2026-01-01"),
            rest("<!-- sova-addressed: sha=ccccccc -->", "2026-01-02"),
            rest("<!-- sova-review: approve sha=ddddddd -->", "2026-01-03", login="someone"),
            rest(f"<!-- sova-addressed: sha=bbbbbbb -->\n{cycle_marker('c1')}", "2026-01-04"),
        ]

        assert cycle_start_sha(reviews, _LOGIN, "bbbbbbb" + "0" * 33) == "ccccccc"
        assert cycle_start_sha(reviews, _LOGIN, "eeeeeee") == "bbbbbbb"
        assert cycle_start_sha(reviews, _LOGIN, "eeeeeee", amend_round=True) == "ccccccc"
        assert cycle_start_sha(reviews, _LOGIN, "eeeeeee", cycle_id="c1") == "ccccccc"
        # Nothing was pushed since the review of this head: the cycle ends where it started.
        assert cycle_start_sha(reviews[:1], _LOGIN, "aaaaaaa") == "aaaaaaa"
        assert cycle_start_sha(reviews[2:3], _LOGIN, "bbbbbbb") is None
