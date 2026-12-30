"""Tests for sova.core.spec_utils: issue-revision hashing and spec staleness (#1310)."""

from __future__ import annotations

import pytest

from sova.adapters.base import Task
from sova.core.spec_utils import compute_issue_revision_hash, spec_is_current


def _task(title: str = "Fix the thing", body: str = "Do the thing.") -> Task:
    return Task(id="42", title=title, body=body)


class TestComputeIssueRevisionHash:
    @pytest.mark.parametrize(
        ("first", "second"),
        [
            pytest.param(("Title A", "Body text"), ("Title B", "Body text"), id="title-changed"),
            pytest.param(("Title", "Body A"), ("Title", "Body B"), id="body-changed"),
            pytest.param(
                (
                    "Title",
                    "## Original Description\n\nDo the thing.\n\n---\n\n## Implementation Spec\n\nSpec stuff here.\n",
                ),
                (
                    "Title",
                    "## Original Description\n\nDo a completely different thing.\n\n---\n\n"
                    "## Implementation Spec\n\nSpec stuff here.\n",
                ),
                id="real-change-after-original-description-writeback",
            ),
        ],
    )
    def test_changes_with_content(self, first: tuple[str, str], second: tuple[str, str]) -> None:
        assert compute_issue_revision_hash(*first) != compute_issue_revision_hash(*second)

    def test_empty_body(self) -> None:
        digest = compute_issue_revision_hash("Title", "")

        assert len(digest) == 12
        assert digest != compute_issue_revision_hash("Title", "Body text")


class TestSpecIsCurrent:
    def test_hash_comparison_is_case_insensitive(self) -> None:
        task = _task()
        digest = compute_issue_revision_hash(task.title, task.body).upper()
        spec_text = f"# Spec: Fix the thing\n\n**Issue revision**: {digest}\n"
        assert spec_is_current(spec_text, task) is True

    def test_hash_of_wrong_length_is_rejected(self) -> None:
        """A value that is hex but not exactly 12 chars must not be accepted as a hash."""
        task = _task()
        digest = compute_issue_revision_hash(task.title, task.body)
        spec_text = f"# Spec: Fix the thing\n\n**Issue revision**: {digest[:10]}\n"
        assert spec_is_current(spec_text, task) is False
