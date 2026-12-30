"""Tests for the shared PR-body helpers: prompt assembly, the closing ``## Issue`` section,
and section-based body assembly.
"""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from sova.config.models import CommitConfig, ProjectConfig
from sova.core.context import ExecutionContext
from sova.core.steps._pr_body import (
    TITLE_MARKER,
    apply_sections,
    classify_sections,
    compose_body,
    generate_pr_body_text,
    record_section_hashes,
    split_sections,
    split_title_tail,
    truncate_diff,
)
from sova.core.steps._pr_body import build_prompt as build_pr_body_prompt
from sova.llm.errors import LLMTimeoutError
from sova.llm.models import LLMResult
from sova.utils.gh import IssueLinks, parse_issue_links


def _ctx(tmp_path: Path, issue_number: str = "42") -> ExecutionContext:
    return ExecutionContext(
        project_dir=tmp_path,
        config=ProjectConfig(),
        adapter=None,
        issue_number=issue_number,
        role="developer",
    )


class TestComposeBody:
    def test_github_appends_closes(self) -> None:
        body = compose_body("## Summary\n- stuff", "42", is_jira=False)
        assert body == "## Summary\n- stuff\n\n## Issue\n\nCloses #42\n"

    def test_github_does_not_strip_inline_mention_of_the_issue(self) -> None:
        """A sentence that merely mentions the issue inline must survive untouched:
        only a line that is *only* a closing reference is a stray echo."""
        body = compose_body("## Summary\n- This PR fixes #42 by rewiring the parser.", "42", is_jira=False)
        assert "This PR fixes #42 by rewiring the parser." in body
        assert "## Issue" in body
        assert "Closes #42" in body

    def test_closing_keyword_for_another_issue_is_put_in_a_code_span(self) -> None:
        """PR #1364's generated Test plan said "its original text closes #12 and #1340", so GitHub
        listed the PR as closing #12 and the dashboard showed it as issue 12's PR."""
        sections = "## Test plan\n- cases for the PR #1351 body (its original text closes #12 and #1340)"
        body = compose_body(sections, "1354", is_jira=False)
        assert "(its original text `closes #12` and #1340)" in body
        assert parse_issue_links(body) == IssueLinks(closes=("1354",), part_of=())

    def test_jira_neutralizes_inline_closing_keyword(self) -> None:
        """A JIRA body never carries a live GitHub closing keyword in any
        position: an inline mid-sentence mention still refers to a real
        GitHub issue number in this repo and would auto-close it on merge."""
        body = compose_body(
            "## Summary\n- This change fixes #123 in the dashboard parser.",
            "123",
            is_jira=True,
            jira_link="JIRA: https://x/123",
        )
        assert "fixes #123" not in body.lower()
        assert "closes #123" not in body.lower()
        assert "This change addresses #123 in the dashboard parser." in body
        assert "JIRA: https://x/123" in body


class TestSplitAndApplySections:
    def test_split_sections_round_trips(self) -> None:
        markdown = "## Summary\n- a\n\n## Review guidance\n- b\n\n## Test plan\n- c"
        sections = split_sections(markdown)
        assert sections == {"Summary": "- a", "Review guidance": "- b", "Test plan": "- c"}

    def test_a_generated_heading_in_another_case_is_replaced_and_keeps_its_spelling(self) -> None:
        updated = apply_sections("## Test Plan\nold\n", split_sections("## TEST PLAN\nnew"))
        assert updated == "## Test Plan\n\nnew\n"

    def test_a_generated_heading_restated_in_another_case_is_one_section(self) -> None:
        assert split_sections("## Test plan\n- a\n\n## Test Plan\n- b") == {"Test plan": "- a\n\n- b"}

    def test_other_headings_stay_case_sensitive(self) -> None:
        assert apply_sections("## issue\nold\n", {"Issue": "new"}) == "## issue\nold\n\n## Issue\n\nnew\n"


class TestSectionOwnership:
    """The marker proves a section is still SOVA's text; any doubt about it keeps the section."""

    _BODY = "## Summary\n- a\n- b\n\n## Review guidance\n- c\n\n## Test plan\n- d\n\n## Issue\n\nCloses #42\n"
    _ALL = ("Summary", "Review guidance", "Test plan")

    @pytest.mark.parametrize(
        ("pattern", "replacement"),
        [
            pytest.param(r"<!--.*-->", "", id="absent"),
            pytest.param(r"(<!--.*-->)", r"\1\n\1", id="twice"),
            pytest.param(r"(<!--.*-->)", r"\1\n<!-- sova-pr-sections", id="second-one-unterminated"),
            pytest.param(r" -->", "", id="unterminated"),
            pytest.param(r": summary=.*-->", "-->", id="empty"),
            pytest.param(r"summary=\w+", "summary=xyz", id="not-a-hash"),
            pytest.param(r"summary=", "overview=", id="unknown-section"),
            pytest.param(r"(summary=\w+)", r"\1, \1", id="section-listed-twice"),
        ],
    )
    def test_a_marker_that_is_not_exactly_one_valid_one_keeps_everything(self, pattern: str, replacement: str) -> None:
        body = re.sub(pattern, replacement, record_section_hashes(self._BODY), count=1)
        assert classify_sections(body) == ((), self._ALL)

    def test_a_repeated_section_gets_no_hash(self) -> None:
        body = record_section_hashes("## Summary\n- a\n\n## Test plan\n- b\n\n## Test Plan\n- c\n")
        assert classify_sections(body) == (("Summary",), ("Test plan",))
        assert "test plan=" not in body.partition("\n")[0]


class TestBuildPrompt:
    """The prompt's issue section: it never asks for acceptance verdicts."""

    def test_github_issue_prompt_carries_the_issue_and_no_verdict_request(self, tmp_path: Path) -> None:
        prompt = build_pr_body_prompt(
            _ctx(tmp_path),
            task_title="Fix the bug",
            issue_body="## Acceptance Criteria\n- [ ] First thing works\n",
            commit_log="abc123 fix: thing",
            diff_stat=" src/app.py | 1 +",
            diff_content="diff --git a/src/app.py",
        )

        assert 'Do NOT use "Closes #42"' in prompt
        assert "Fix the bug" in prompt
        assert "ACCEPTANCE_VERDICTS" not in prompt
        # The bare "Output ONLY the markdown body ... no preamble" sentence must not appear verbatim
        # when a trailing title block is also requested: it contradicts the later instruction.
        assert "no preamble). Start directly" not in prompt
        assert "and nothing else" in prompt

    @pytest.mark.parametrize("issue_cut", [False, True])
    @pytest.mark.parametrize("diff_cut", [False, True])
    def test_a_cut_input_replaces_the_gap_check(self, diff_cut: bool, issue_cut: bool, tmp_path: Path) -> None:
        """Told to report gaps against text it was not shown, the model calls the part that was cut missing."""
        prompt = build_pr_body_prompt(
            _ctx(tmp_path),
            task_title="Fix the bug",
            issue_body="b" * (501 if issue_cut else 500),
            commit_log="",
            diff_stat="",
            diff_content=truncate_diff("+" * (101 if diff_cut else 100), True, 100),
        )

        assert ("The diff content below was cut" in prompt) is diff_cut
        assert ("The issue body below was cut" in prompt) is issue_cut
        assert ("Never mention in the description that any input was cut" in prompt) is (diff_cut or issue_cut)
        assert ("note it explicitly" in prompt) is not (diff_cut or issue_cut)

    def test_an_issueless_run_is_not_told_about_an_issue_body_it_does_not_get(self, tmp_path: Path) -> None:
        prompt = build_pr_body_prompt(
            _ctx(tmp_path, issue_number=""),
            task_title="Ad-hoc cleanup",
            issue_body="b" * 501,
            commit_log="",
            diff_stat="",
            diff_content="",
        )
        assert "The issue body below was cut" not in prompt


class TestSplitTitleTail:
    def test_splits_marker_and_candidate_title(self) -> None:
        raw = f"## Summary\n- stuff\n{TITLE_MARKER}\nfeat(core): add widget"
        body, title = split_title_tail(raw)
        assert body == "## Summary\n- stuff"
        assert title == "feat(core): add widget"

    @pytest.mark.parametrize(
        "raw",
        [
            pytest.param("## Summary\n- stuff", id="no-marker"),
            pytest.param(f"## Summary\n- stuff\n{TITLE_MARKER}\n", id="marker-with-no-following-content"),
        ],
    )
    def test_returns_none_title(self, raw: str) -> None:
        body, title = split_title_tail(raw)
        assert body == "## Summary\n- stuff"
        assert title is None

    def test_rejects_a_candidate_that_is_itself_another_marker(self) -> None:
        """A model that omits the title line leaves the next marker as the next non-blank line;
        consuming that as the "title" would destroy it."""
        raw = f"## Summary\n- stuff\n{TITLE_MARKER}\n\n<!-- OTHER -->\n- kept"
        remainder, title = split_title_tail(raw)

        assert title is None
        assert remainder == raw


class TestTruncateDiff:
    def test_diff_exactly_at_the_cap_is_untouched(self) -> None:
        assert truncate_diff("x" * 100, True, 100) == "x" * 100


class TestGeneratePrBodyText:
    @staticmethod
    def _call(tmp_path: Path, invoke: AsyncMock, *, full_diff: str = "x" * 1000, diff_succeeded: bool = True, **commit):
        ctx = _ctx(tmp_path)
        ctx.config.commit = CommitConfig(**commit)
        return generate_pr_body_text(
            ctx,
            invoke,
            task_title="Title",
            issue_body="",
            commit_log="log",
            diff_stat="stat",
            full_diff=full_diff,
            diff_succeeded=diff_succeeded,
            request_title=False,
        )

    @staticmethod
    def _result() -> LLMResult:
        return LLMResult(text="## Summary", model="m", cost_usd=Decimal(0))

    async def test_timeout_is_retried_once_with_half_the_diff_cap(self, tmp_path: Path) -> None:
        invoke = AsyncMock(side_effect=[LLMTimeoutError("t"), self._result()])
        await self._call(tmp_path, invoke, pr_body_diff_cap=200)

        assert invoke.await_count == 2
        retry_prompt = invoke.call_args.args[0]
        assert "The diff content below was cut" in retry_prompt
        assert "x" * 100 in retry_prompt
        assert "x" * 101 not in retry_prompt

    async def test_timeout_on_an_empty_diff_is_not_retried_with_the_same_prompt(self, tmp_path: Path) -> None:
        invoke = AsyncMock(side_effect=LLMTimeoutError("t"))
        with pytest.raises(LLMTimeoutError):
            await self._call(tmp_path, invoke, full_diff="")
        assert invoke.await_count == 1
