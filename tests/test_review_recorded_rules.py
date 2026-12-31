"""Issue #1813: the shared review is given the project's recorded mistakes and its most-repeated rules."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy.exc import OperationalError
from structlog.testing import capture_logs

from sova.adapters.base import Task, TaskState
from sova.config.models import ProjectConfig, ReviewConfig, ReviewPanelConfig
from sova.core.context import ExecutionContext
from sova.core.review.comments import DIFF_CHUNK_SIZE
from sova.core.review.panel import run_panel_review
from sova.core.review.recorded_rules import RULES_BLOCK_LIMIT, load_rules_block
from sova.core.review.run import run_single_review
from sova.db.models import PrRetro
from sova.db.session import get_session
from sova.knowledge.retro import COMMON_MISTAKES_PATH, TOP_RULES_LIMIT
from sova.llm.models import LLMResult
from sova.roles.reviewer import ReviewerRole
from tests.process_fakes import init_git_project

pytestmark = pytest.mark.usefixtures("reset_db_rows")

_MISTAKE = "- **Falsy default** (occurrences: 4): flag an added `x or default`."
_RULE = "- **Fan-out audit**: grep every producer and consumer."
# More than the block holds.
_LONG_LIST = "\n".join(f"- **Mistake {i}**: {'x' * 1_000}" for i in range(20))
_PANELS = {
    "single": ReviewPanelConfig(),
    "panel": ReviewPanelConfig(enabled=True),
    "panel per dimension": ReviewPanelConfig(enabled=True, combined=False),
}


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return init_git_project(tmp_path / "project")


def _write_mistakes(root: Path, content: str | bytes) -> None:
    path = root / COMMON_MISTAKES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode())


async def _record_repeats(root: Path, *rules: tuple[str, str], text: str = _RULE) -> None:
    """Record one merged PR that broke each of *rules*, with *text* as what AGENTS.md says."""
    (root / "AGENTS.md").write_text(f"{text}\n", encoding="utf-8")
    findings = [
        {"id": f"F{i}", "severity": "high", "rule": {"file": file, "label": label}, "same_as": None}
        for i, (file, label) in enumerate(rules)
    ]
    async with await get_session(root) as session:
        session.add(
            PrRetro(
                pr_number=1,
                merged_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
                review_rounds=1,
                address_cycles=0,
                cost_usd=Decimal("1"),
                classify_cost_usd=Decimal("0"),
                classify_model="m",
                findings_by_severity={},
                kinds_digest="d" * 64,
                kinds_count=1,
                findings=findings,
            )
        )
        await session.commit()


class TestLoadRulesBlock:
    async def test_a_repeated_rule_without_current_text_is_left_out(self, project: Path) -> None:
        await _record_repeats(project, ("AGENTS.md", "Fan-out audit"), ("AGENTS.md", "Removed rule"))

        block = await load_rules_block(project)

        assert _RULE in block
        assert "Removed rule" not in block
        assert "rule text unavailable" not in block

    async def test_an_empty_rule_catalog_is_not_a_read_failure(self, project: Path) -> None:
        await _record_repeats(project, ("AGENTS.md", "Removed rule"), text="")

        with capture_logs() as logs:
            block = await load_rules_block(project)

        assert block == ""
        assert not [entry for entry in logs if entry["log_level"] == "warning"]

    async def test_a_repeated_mistake_followed_by_prose_and_a_heading_appears_once(self, project: Path) -> None:
        _write_mistakes(project, f"{_MISTAKE}\n\nSeen twice since.\n\n## Shell\n\n- **Other**: x\n")
        await _record_repeats(project, (COMMON_MISTAKES_PATH, "Falsy default"))

        block = await load_rules_block(project)

        assert block.count("**Falsy default**") == 1
        rules, mistakes = block.split("### Recorded mistakes\n")
        assert "Seen twice since." in rules
        assert "## Shell\n- **Other**" in mistakes

    async def test_an_unreadable_mistakes_file_is_warned_about_and_keeps_the_other_rules(self, project: Path) -> None:
        _write_mistakes(project, b"- **Bad**: \xff\xfe\n")
        # On equal counts the mistakes rank first, so they would take every place among the top rules.
        mistakes = [(COMMON_MISTAKES_PATH, f"Bad {i}") for i in range(TOP_RULES_LIMIT)]
        await _record_repeats(project, ("AGENTS.md", "Fan-out audit"), *mistakes)

        with capture_logs() as logs:
            block = await load_rules_block(project)

        assert _RULE in block
        assert "**Bad" not in block
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["review.mistakes_unreadable"]

    async def test_an_unreadable_database_is_warned_about_and_keeps_the_mistakes(self, project: Path) -> None:
        _write_mistakes(project, _MISTAKE)
        error = OperationalError("select", {}, Exception("refused"))

        with patch("sova.knowledge.retro.load_retro_rows", AsyncMock(side_effect=error)), capture_logs() as logs:
            block = await load_rules_block(project)

        assert "**Falsy default**" in block
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["review.top_rules_unreadable"]

    @pytest.mark.parametrize(
        "failure", [{"side_effect": OSError("no git")}, {"return_value": None}], ids=["not started", "git failed"]
    )
    async def test_an_unknown_primary_checkout_is_warned_about_and_gives_no_block(
        self, project: Path, failure: dict[str, object]
    ) -> None:
        _write_mistakes(project, _MISTAKE)
        lookup = AsyncMock(**failure)

        with patch("sova.core.review.recorded_rules.find_primary_worktree_root", lookup), capture_logs() as logs:
            assert await load_rules_block(project) == ""
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["review.recorded_rules_unreadable"]

    async def test_a_missing_database_is_not_created(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("SOVA_DATABASE_URL")

        assert await load_rules_block(project) == ""
        assert not (project / ".claude").exists()

    async def test_a_cut_keeps_the_top_rules_and_the_newest_mistakes(self, project: Path) -> None:
        _write_mistakes(project, _LONG_LIST)
        await _record_repeats(project, ("AGENTS.md", "Fan-out audit"))

        with capture_logs() as logs:
            block = await load_rules_block(project)

        assert RULES_BLOCK_LIMIT - 1_100 < len(block) <= RULES_BLOCK_LIMIT
        assert _RULE in block
        kept = [int(n) for n in re.findall(r"\*\*Mistake (\d+)\*\*", block)]
        assert kept == list(range(kept[0], 20))
        assert "were left out here" in block
        [cut] = [e for e in logs if e["event"] == "review.recorded_rules_cut"]
        assert cut["dropped_chars"] == sum(len(e) + 1 for e in _LONG_LIST.splitlines()[: kept[0]])

    @pytest.mark.parametrize(
        ("huge", "kept", "gone"),
        [
            ("- **Huge**: a\n" + f"  {'z' * 50}\n" * 400, "**Huge**", "**Older**"),
            (f"- **Huge**: {'z' * 20_000}\n", "**Older**", "**Huge**"),
        ],
        ids=["many lines", "one line"],
    )
    async def test_an_entry_over_the_limit_is_cut_at_a_line(
        self, project: Path, huge: str, kept: str, gone: str
    ) -> None:
        """A one-line entry has no line to cut at, so it makes way for the entry before it."""
        _write_mistakes(project, f"- **Older**: {'y' * 60}\n{huge}")
        await _record_repeats(project, ("AGENTS.md", "Fan-out audit"))

        block = await load_rules_block(project)

        assert len(block) <= RULES_BLOCK_LIMIT
        assert _RULE in block
        assert kept in block
        assert gone not in block
        assert {len(line) for line in block.splitlines() if line.startswith("  z")} <= {52}


def _ctx(root: Path, panel: ReviewPanelConfig | None = None) -> ExecutionContext:
    return ExecutionContext(
        project_dir=root,
        config=ProjectConfig(review=ReviewConfig(panel=panel or ReviewPanelConfig())),
        adapter=AsyncMock(),
        issue_number="42",
        branch_name="feat/issue-42",
        task=_task(),
    )


def _task() -> Task:
    return Task(id="42", title="Add files", body="Add them.", state=TaskState.IN_PROGRESS)


@pytest.fixture
def model() -> Iterator[AsyncMock]:
    """The provider behind both review modes: every call is a clean review."""

    async def review(prompt: str, **_kwargs: object) -> LLMResult:
        combined = {"summaries": dict.fromkeys(ReviewPanelConfig().dimensions, "ok")}
        reply = {"findings": [], **(combined if prompt.startswith("You are a review panel") else {"summary": "ok"})}
        return LLMResult(text=json.dumps(reply), model="m", cost_usd=Decimal("0"))

    mock = AsyncMock(side_effect=review)
    with patch("sova.core.review.run.invoke", mock), patch("sova.core.review.panel.invoke", mock):
        yield mock


def _prompts(model: AsyncMock) -> list[str]:
    return [call.args[0] for call in model.await_args_list]


class TestReviewPrompts:
    @pytest.mark.parametrize("mode", _PANELS)
    async def test_no_recorded_rule_leaves_the_prompt_without_a_block(
        self, project: Path, model: AsyncMock, mode: str
    ) -> None:
        await ReviewerRole()._run_review(_ctx(project, _PANELS[mode]), _task(), "diff --git a/a.py b/a.py", ["a.py"])

        assert _prompts(model)
        assert not any("recorded rule" in prompt.lower() for prompt in _prompts(model))

    @pytest.mark.parametrize(("block_size", "parts"), [(0, 1), (RULES_BLOCK_LIMIT, 2)])
    async def test_the_diff_is_split_at_what_the_block_leaves(
        self, project: Path, model: AsyncMock, block_size: int, parts: int
    ) -> None:
        diff = "diff --git a/a.py b/a.py\n" + "+" * (DIFF_CHUNK_SIZE - 5_000) + "\ndiff --git a/b.py b/b.py\n+y"
        block = "r" * block_size

        await run_single_review(_ctx(project), _task(), diff, ["a.py", "b.py"], None, rules_block=block)
        assert model.await_count == parts
        await run_panel_review(_task(), diff, ["a.py", "b.py"], _PANELS["panel"], rules_block=block)
        assert model.await_count == 2 * parts

    @pytest.mark.parametrize(
        ("mode", "mistakes", "added", "used"),
        [
            ("single", "", 1, True),
            ("single", _LONG_LIST, 1, False),
            ("single", _LONG_LIST, DIFF_CHUNK_SIZE - 6_000, True),
            ("panel", "", 1, False),
        ],
        ids=["no block", "adds a part beside the block", "split without it too", "panel"],
    )
    async def test_function_context_is_shown_when_it_adds_no_part(
        self, project: Path, model: AsyncMock, mode: str, mistakes: str, added: int, used: bool
    ) -> None:
        _write_mistakes(project, mistakes)
        tail = f"+{'x' * added}\ndiff --git a/b.py b/b.py\n+y\n"
        diff = f"diff --git a/a.py b/a.py\n{tail}"
        wide = f"diff --git a/a.py b/a.py\n {'c' * (DIFF_CHUNK_SIZE - 5_000 - added)}\n{tail}"

        with patch("sova.core.review.run.function_context_diff", AsyncMock(return_value=wide)):
            await ReviewerRole()._run_review(
                _ctx(project, _PANELS[mode]), _task(), diff, ["a.py", "b.py"], head_sha="head"
            )

        assert ("c" * 100 in _prompts(model)[0]) is used
