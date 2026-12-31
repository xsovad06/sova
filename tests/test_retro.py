"""Tests for sova/knowledge/retro.py and the `sova retro` command group (issue #744)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import typer
from sqlalchemy import select
from typer.testing import CliRunner

from sova.cli.commands.retro import _backfill, _report
from sova.cli.commands.retro import app as retro_app
from sova.db import session as db_session
from sova.db.models import PrRetro, TaskRun
from sova.db.session import get_session
from sova.knowledge.retro import (
    COMMON_MISTAKES_PATH,
    RetroClassificationError,
    RetroError,
    RetroFinding,
    RuleBullet,
    RuleCatalog,
    build_report,
    collect_pr_review_data,
    load_rule_bullets,
    parse_classification,
    parse_rule_bullets,
    record_pr_retro,
)
from sova.llm.models import LLMResult
from tests.process_fakes import FakeGh, FakeLLMProvider, git

runner = CliRunner()

_T0 = datetime(2026, 10, 1, tzinfo=timezone.utc)


def _rule(file: str, label: str, text: str = "") -> RuleBullet:
    return RuleBullet(file=file, label=label, raw_label=label, text=text or f"- **{label}**: rule text")


def _finding(fid: str, round_: int | None, *, severity: str = "medium", source: str = "reviewer") -> RetroFinding:
    return RetroFinding(id=fid, round=round_, source=source, severity=severity, file="a.py", text=f"text {fid}")


def _catalog(*rules: RuleBullet) -> RuleCatalog:
    return RuleCatalog(bullets=list(rules), first_seen={(r.file, r.raw_label): _T0 - timedelta(days=30) for r in rules})


_LATE_RULE = _rule("AGENTS.md", "Late rule")
_LATE_CATALOG = RuleCatalog(
    bullets=[_LATE_RULE], first_seen={(_LATE_RULE.file, _LATE_RULE.raw_label): _T0 + timedelta(days=30)}
)


def _llm(payload: object, cost: str = "0.01") -> LLMResult:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return LLMResult(text=text, model="claude-haiku-5-5", cost_usd=Decimal(cost))


class TestParseRuleBullets:
    def test_reads_top_level_bold_bullets_with_continuations_and_disambiguates_repeats(self) -> None:
        content = (
            "# Title\n"
            "## Python\n"
            "- **No emojis**: not in code\n"
            "- **Line length**: 120 max\n"
            "  continued on an indented line\n"
            "  - **nested bullet** is not a rule of its own\n"
            "## Markdown\n"
            "- **No emojis**: not in docs\n"
            "```bash\n"
            "- **inside a fence** is not a rule\n"
            "```\n"
            "* plain bullet\n"
        )

        bullets = parse_rule_bullets("AGENTS.md", content)

        assert [b.label for b in bullets] == ["No emojis [Python]", "Line length", "No emojis [Markdown]"]
        assert [b.raw_label for b in bullets] == ["No emojis", "Line length", "No emojis"]
        assert bullets[1].text == "- **Line length**: 120 max\n  continued on an indented line"
        assert {b.file for b in bullets} == {"AGENTS.md"}


class TestRuleCatalog:
    def test_in_force_hides_rules_written_after_the_review_and_mistakes_citing_this_or_a_later_pr(self) -> None:
        early = _rule("AGENTS.md", "Early")
        late = _rule("AGENTS.md", "Late")
        uncommitted = _rule("CLAUDE.md", "Uncommitted")
        uncited = _rule(COMMON_MISTAKES_PATH, "Uncited mistake", "- **Uncited mistake** (occurrences: 2): x")
        cited = _rule(COMMON_MISTAKES_PATH, "Cited mistake", "- **Cited mistake**: seen in PR #100 and PR #120")
        catalog = RuleCatalog(
            bullets=[early, late, uncommitted, uncited, cited],
            first_seen={(r.file, r.raw_label): _T0 + timedelta(days=d) for r, d in ((early, -1), (late, 1))},
        )

        assert [r.label for r in catalog.in_force(_T0, pr_number=120)] == ["Early", "Uncited mistake"]
        assert [r.label for r in catalog.in_force(_T0, pr_number=121)] == ["Early", "Uncited mistake", "Cited mistake"]


async def test_load_rule_bullets_raises_for_a_root_without_bold_labelled_bullets(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("- a plain bullet, no bold label\n", encoding="utf-8")

    with pytest.raises(RetroError, match="no recorded rules"):
        await load_rule_bullets(tmp_path)


async def _seed_runs(pr: int = 7, *, start: datetime = _T0, project_dir: Path | None = None) -> None:
    def run(role: str, minute: int, handoff: dict | None, cost: str = "1") -> TaskRun:
        return TaskRun(
            role=role,
            status="completed",
            pr_number=pr,
            handoff_json=handoff,
            total_cost_usd=Decimal(cost),
            started_at=start + timedelta(minutes=minute),
        )

    review1 = {
        "pending_findings": [
            {"file": "a.py", "severity": 6, "category": "bug", "description": "first   finding"},
            {"file": "", "severity": 3, "category": "incomplete-review", "description": "chunk 2 unreviewed"},
        ]
    }
    review2 = {"pending_findings": [{"file": "a.py", "severity": 2, "category": "style", "description": "second"}]}
    address = {
        "phase": "address_review",
        "addressed_findings": [
            {"file": "a.py", "severity": 6, "category": "bug", "description": "reviewer copy"},
            {"file": "a.py", "severity": 6, "source": "github-review", "description": "re-read review"},
            {"source": "sonarcloud", "severity": "MAJOR", "file_path": "b.py", "tool_id": "S1", "message": "sonar"},
            {"source": "sonarcloud", "severity": "coverage", "file_path": "project-wide", "message": "Coverage"},
            {
                "source": "coderabbit",
                "severity": "MAJOR",
                "file_path": "c.py",
                "tool_id": "T1",
                "message": "rabbit <details>tool output</details> says",
            },
        ],
    }
    address_again = {"phase": "address_review", "addressed_findings": [address["addressed_findings"][2]]}
    legacy_rabbit = {
        "phase": "develop",
        "addressed_findings": [{"file": "d.py", "severity": 6, "source": "coderabbit", "description": "old shape"}],
    }
    async with await get_session(project_dir) as session:
        session.add_all(
            [
                run("developer", 0, legacy_rabbit),
                run("reviewer", 10, review1),
                run("reviewer", 15, None),
                # A review that reviewed nothing is not a round (its cost still counts).
                run("reviewer", 17, {"phase": "review", "summary": "LLM review unavailable (timed out): x"}, "0"),
                run("developer", 20, address),
                run("command:address-pr", 25, None),
                run("reviewer", 30, review2),
                run("developer", 40, address_again),
                TaskRun(role="reviewer", status="completed", pr_number=8, handoff_json=review2),
            ]
        )
        await session.commit()


@pytest.mark.usefixtures("reset_db_rows")
class TestCollectPrReviewData:
    async def test_collects_reviewer_rounds_and_external_findings_once(self) -> None:
        await _seed_runs()

        async with await get_session() as session:
            data = await collect_pr_review_data(session, 7)

        assert data.review_rounds == 2
        assert data.address_cycles == 3
        assert data.cost_usd == Decimal("7")
        assert data.first_review_at == _T0 + timedelta(minutes=10)
        assert [(f.id, f.round, f.source, f.severity, f.file, f.text) for f in data.findings] == [
            ("F1", 1, "reviewer", "high", "a.py", "first finding"),
            ("F2", 2, "reviewer", "low", "a.py", "second"),
            ("F3", None, "coderabbit", "high", "d.py", "old shape"),
            ("F4", None, "sonarcloud", "medium", "b.py", "sonar"),
            ("F5", None, "coderabbit", "medium", "c.py", "rabbit says"),
        ]


class TestParseClassification:
    _RULES = [_rule("AGENTS.md", "A"), _rule("AGENTS.md", "B")]
    _FINDINGS = [_finding("F1", 1), _finding("F2", 2), _finding("F3", None, source="sonarcloud")]

    @pytest.mark.parametrize(
        "items",
        [
            "not json at all",
            {"verdicts": []},
            [{"id": "F1", "rule": None, "same_as": None, "why": ""}, {"id": "F2", "rule": None, "same_as": None}],
            [
                {"id": "F1", "rule": None, "same_as": None, "why": ""},
                {"id": "F1", "rule": None, "same_as": None, "why": ""},
                {"id": "F2", "rule": None, "same_as": None, "why": ""},
                {"id": "F3", "rule": None, "same_as": None, "why": ""},
            ],
            [
                {"id": "F1", "rule": "K9", "same_as": None, "why": "x"},
                {"id": "F2", "rule": None, "same_as": None, "why": ""},
                {"id": "F3", "rule": None, "same_as": None, "why": ""},
            ],
            [
                {"id": "F1", "rule": "K1", "same_as": None, "why": " "},
                {"id": "F2", "rule": None, "same_as": None, "why": ""},
                {"id": "F3", "rule": None, "same_as": None, "why": ""},
            ],
            [
                {"id": "F1", "rule": None, "same_as": "F2", "why": ""},
                {"id": "F2", "rule": None, "same_as": None, "why": ""},
                {"id": "F3", "rule": None, "same_as": None, "why": ""},
            ],
            [
                {"id": "F1", "rule": None, "same_as": None, "why": ""},
                {"id": "F2", "rule": None, "same_as": None, "why": ""},
                {"id": "F3", "rule": None, "same_as": "F1", "why": ""},
            ],
        ],
        ids=[
            "no-json",
            "no-findings-key",
            "missing-key-in-entry-and-missing-id",
            "duplicate-id",
            "unknown-rule",
            "empty-why",
            "same-as-later-round",
            "same-as-on-external",
        ],
    )
    def test_rejects_anything_short_of_one_valid_verdict_per_finding(self, items: object) -> None:
        reply = (
            items if isinstance(items, str) else json.dumps(items if isinstance(items, dict) else {"findings": items})
        )

        with pytest.raises(RetroClassificationError):
            parse_classification(reply, self._RULES, self._FINDINGS)


@pytest.mark.usefixtures("reset_db_rows")
class TestRecordPrRetro:
    _CATALOG = _catalog(_rule("AGENTS.md", "Fan-out audit"), _rule(COMMON_MISTAKES_PATH, "x or default"))
    _REPLY = {
        "findings": [
            {"id": "F1", "rule": "K1", "same_as": None, "why": "missed a consumer"},
            {"id": "F2", "rule": "K2", "same_as": "F1", "why": "same"},
            {"id": "F3", "rule": None, "same_as": None, "why": ""},
            {"id": "F4", "rule": "K2", "same_as": None, "why": "falsy default"},
            {"id": "F5", "rule": None, "same_as": None, "why": ""},
        ]
    }

    async def _record(self, invoke: AsyncMock, *, force: bool = False, pr: int = 7, catalog: RuleCatalog | None = None):
        with patch("sova.knowledge.retro.invoke", invoke):
            return await record_pr_retro(
                Path.cwd(),
                pr,
                merged_at=_T0 + timedelta(days=2),
                catalog=catalog if catalog is not None else self._CATALOG,
                model="claude-haiku-5-5",
                force=force,
            )

    async def _rows(self) -> list[PrRetro]:
        async with await get_session() as session:
            return list((await session.execute(select(PrRetro))).scalars())

    async def test_stores_one_row_with_counts_repeats_and_digest(self) -> None:
        await _seed_runs()
        invoke = AsyncMock(return_value=_llm(self._REPLY, cost="0.02"))

        outcome = await self._record(invoke)

        assert outcome.status == "recorded"
        [row] = await self._rows()
        assert (row.pr_number, row.review_rounds, row.address_cycles) == (7, 2, 3)
        assert row.cost_usd == Decimal("7") and row.classify_cost_usd == Decimal("0.02")
        assert row.classify_model == "claude-haiku-5-5"
        # F2 re-raises F1, so it is not counted again.
        assert row.findings_by_severity == {"critical": 0, "high": 2, "medium": 2, "low": 0, "unknown": 0}
        assert row.kinds_count == 2 and len(row.kinds_digest) == 64
        repeats = [(f["id"], f["rule"]) for f in row.findings if f["rule"]]
        assert repeats == [
            ("F1", {"file": "AGENTS.md", "label": "Fan-out audit"}),
            ("F2", {"file": COMMON_MISTAKES_PATH, "label": "x or default"}),
            ("F4", {"file": COMMON_MISTAKES_PATH, "label": "x or default"}),
        ]
        [segment] = invoke.call_args.kwargs["untrusted_segments"]
        assert invoke.call_args.kwargs["tools"] is False
        assert "first finding" in segment and segment in invoke.call_args.args[0]

    async def test_skips_a_recorded_pr_unless_forced(self) -> None:
        await _seed_runs()
        await self._record(AsyncMock(return_value=_llm(self._REPLY)))
        invoke = AsyncMock(return_value=_llm(self._REPLY, cost="0.05"))

        assert (await self._record(invoke)).status == "skipped"
        invoke.assert_not_called()

        assert (await self._record(invoke, force=True)).status == "recorded"
        [row] = await self._rows()
        assert row.classify_cost_usd == Decimal("0.05")

    async def test_pr_without_review_data_is_not_recorded(self) -> None:
        outcome = await self._record(AsyncMock(), pr=404)

        assert outcome.status == "no_data"
        assert await self._rows() == []

    async def test_no_rules_leaves_an_existing_row_untouched_under_force(self) -> None:
        await _seed_runs()
        await self._record(AsyncMock(return_value=_llm(self._REPLY)))

        outcome = await self._record(AsyncMock(), catalog=_LATE_CATALOG, force=True)

        assert outcome.status == "no_rules"
        assert len(await self._rows()) == 1

    async def test_a_catalog_without_bullets_still_raises(self) -> None:
        await _seed_runs()

        with pytest.raises(RetroError):
            await self._record(AsyncMock(), catalog=_catalog())


def _row(pr: int, month: int, findings: list[dict], **kw: object) -> PrRetro:
    return PrRetro(
        pr_number=pr,
        merged_at=datetime(2026, month, 15, tzinfo=timezone.utc),
        review_rounds=kw.get("rounds", 1),
        address_cycles=kw.get("cycles", 1),
        cost_usd=Decimal(str(kw.get("cost", "10"))),
        classify_cost_usd=Decimal("0.01"),
        classify_model="m",
        findings_by_severity={},
        kinds_digest="d" * 64,
        kinds_count=2,
        findings=findings,
    )


def _f(fid: str, severity: str, rule: tuple[str, str] | None = None, same_as: str | None = None) -> dict:
    return {
        "id": fid,
        "severity": severity,
        "rule": {"file": rule[0], "label": rule[1]} if rule else None,
        "same_as": same_as,
    }


class TestBuildReport:
    def test_monthly_share_counts_medium_or_worse_first_occurrences_and_ranks_rules(self) -> None:
        fan = ("AGENTS.md", "Fan-out audit")
        falsy = (COMMON_MISTAKES_PATH, "x or default")
        rows = [
            _row(1, 9, [_f("F1", "high", fan), _f("F2", "high", fan, same_as="F1"), _f("F3", "low", falsy)]),
            _row(2, 9, [_f("F1", "medium"), _f("F2", "critical", falsy)], rounds=3, cycles=2, cost="20"),
            _row(3, 10, [_f("F1", "medium", fan), _f("F2", "medium")]),
            _row(4, 8, [_f("F1", "high", fan)]),
        ]

        report = build_report(rows, since="2026-09")

        sept, octo = report.months
        assert (sept.month, sept.prs, sept.medium_plus, sept.repeats) == ("2026-09", 2, 3, 2)
        assert (sept.mean_rounds, sept.mean_cycles, sept.mean_cost) == (2.0, 1.5, Decimal("15"))
        assert (octo.month, octo.prs, octo.medium_plus, octo.repeats) == ("2026-10", 1, 2, 1)
        assert (report.medium_plus, report.repeats, report.tracked_repeats) == (5, 3, 2)
        assert [(r.file, r.label, r.count, r.prs) for r in report.top_rules] == [
            ("AGENTS.md", "Fan-out audit", 2, [1, 3]),
            (COMMON_MISTAKES_PATH, "x or default", 1, [2]),
        ]


class TestRetroTopRulesCli:
    @pytest.fixture(autouse=True)
    def _environment(self, tmp_path: Path):
        self.rows = [_row(1, 9, [_f("F1", "high", ("AGENTS.md", "A")), _f("F2", "high", ("AGENTS.md", "B"))])]
        self.bullets = AsyncMock(return_value=[_rule("AGENTS.md", "A", "- **A**: text a")])
        self.dated_catalog = AsyncMock()
        with (
            patch("sova.cli.commands.retro._project_dir", AsyncMock(return_value=tmp_path)),
            patch("sova.knowledge.retro.load_retro_rows", AsyncMock(side_effect=lambda _s: self.rows)),
            patch("sova.knowledge.retro.load_rule_bullets", self.bullets),
            patch("sova.knowledge.retro.load_rule_catalog", self.dated_catalog),
            patch("sova.knowledge.retro.get_session", AsyncMock(return_value=AsyncMock())),
        ):
            yield

    def test_missing_rule_does_not_take_a_place_in_the_limit(self) -> None:
        self.rows[0].findings.extend([_f("F3", "high", ("AGENTS.md", "C")), _f("F4", "high", ("AGENTS.md", "D"))])
        self.bullets.return_value.extend([_rule("AGENTS.md", "C"), _rule("AGENTS.md", "D")])

        result = runner.invoke(retro_app, ["top-rules", "--limit", "3"])

        assert result.exit_code == 0
        assert [(rule["label"], rule["text"], rule["note"]) for rule in json.loads(result.stdout)] == [
            ("A", "- **A**: text a", None),
            ("C", "- **C**: rule text", None),
            ("D", "- **D**: rule text", None),
        ]

    @pytest.mark.parametrize("labels", [[], ["A"]], ids=["none", "fewer than the limit"])
    def test_returns_only_rules_with_current_text(self, labels: list[str]) -> None:
        self.bullets.return_value = [_rule("AGENTS.md", label) for label in labels]

        result = runner.invoke(retro_app, ["top-rules"])

        assert result.exit_code == 0
        assert [rule["label"] for rule in json.loads(result.stdout)] == labels

    def test_an_unreadable_rule_catalog_exits_1_instead_of_printing_rules_without_text(self) -> None:
        self.bullets.side_effect = RetroError("no rules")

        result = runner.invoke(retro_app, ["top-rules"])

        assert result.exit_code == 1
        assert "could not read the repeated rules" in result.output

    @pytest.mark.parametrize("since", ["2026-9", "2026/09", "2026-00", "2026-13", "2026-1\u00b2"])
    def test_report_gives_the_same_usage_error_for_a_malformed_since(self, since: str) -> None:
        assert runner.invoke(retro_app, ["report", "--since", since]).exit_code == 2


class TestRetroCli:
    @pytest.fixture(autouse=True)
    def _environment(self, tmp_path: Path):
        with (
            patch("sova.cli.commands.retro._project_context", AsyncMock(return_value=(tmp_path, "o/r", None, "m"))),
            patch("sova.cli.commands.retro.load_rule_catalog", AsyncMock(return_value=TestRecordPrRetro._CATALOG)),
        ):
            yield

    def test_record_refuses_an_unmerged_pr_without_classifying(self) -> None:
        record = AsyncMock()
        with (
            patch("sova.cli.commands.retro._merged_at", AsyncMock(return_value=None)),
            patch("sova.cli.commands.retro.record_pr_retro", record),
        ):
            result = runner.invoke(retro_app, ["record", "7"])

        assert result.exit_code == 1
        assert "not merged" in result.output
        record.assert_not_called()

    def test_record_exits_non_zero_when_classification_fails(self) -> None:
        with (
            patch("sova.cli.commands.retro._merged_at", AsyncMock(return_value=_T0)),
            patch(
                "sova.cli.commands.retro.record_pr_retro",
                AsyncMock(side_effect=RetroClassificationError("bad reply", cost_usd=Decimal("0.01"))),
            ),
        ):
            result = runner.invoke(retro_app, ["record", "7"])

        assert result.exit_code == 1
        assert "bad reply" in result.output

    @pytest.mark.usefixtures("reset_db_rows")
    async def test_backfill_records_the_rest_after_a_failure_and_exits_non_zero(self, capsys) -> None:
        await _seed_runs(pr=7)
        await _seed_runs(pr=11)
        invoke = AsyncMock(side_effect=[_llm("garbage", cost="0.01"), _llm(TestRecordPrRetro._REPLY, cost="0.02")])
        with (
            patch("sova.cli.commands.retro._merged_prs", AsyncMock(return_value={7: _T0, 11: _T0, 12: _T0})),
            patch("sova.knowledge.retro.invoke", invoke),
            pytest.raises(typer.Exit) as exc_info,
        ):
            await _backfill(project=None, limit=None, dry_run=False)

        output = capsys.readouterr()
        assert exc_info.value.exit_code == 1
        assert "recorded 1, skipped 0, failed 1" in output.out
        assert "$0.0300" in output.out
        async with await get_session() as session:
            recorded = list((await session.execute(select(PrRetro.pr_number))).scalars())
        assert recorded == [11]

    @pytest.mark.usefixtures("reset_db_rows")
    async def test_report_prints_the_monthly_row_the_share_and_the_top_rule(self, tmp_path: Path, capsys) -> None:
        fan = ("AGENTS.md", "Fan-out audit")
        async with await get_session() as session:
            session.add_all(
                [_row(1, 9, [_f("F1", "high", fan), _f("F2", "medium")]), _row(2, 9, [_f("F1", "low", fan)])]
            )
            await session.commit()

        with patch("sova.cli.commands.retro._project_dir", AsyncMock(return_value=tmp_path)):
            await _report(since=None, project=None)

        out = capsys.readouterr().out
        assert "2026-09     2     2        1   50.0%" in out
        assert "repeating a recorded rule: 1 of 2 (50.0%)" in out
        assert "1  AGENTS.md: Fan-out audit (PRs #1)" in out


class TestRetroNoRuleInForceCli:
    """`record` and `backfill` unpatched: a real git project whose only rule was committed after PR 7's review,
    its own SQLite file, a scripted `gh` and the fake provider."""

    _RULE_ADDED = "2026-11-01T00:00:00+00:00"

    @pytest.fixture(autouse=True)
    def _environment(
        self,
        git_project: Path,
        fake_gh: FakeGh,
        fake_provider: FakeLLMProvider,
        monkeypatch: pytest.MonkeyPatch,
        quiet_logs: None,
        _dispose_project_engines: None,
    ):
        # The command's init_db() rebinds these module globals to this test's engine. Restore them afterwards, so a
        # later test is not handed a disposed engine whose next checkout opens a connection nothing ever closes.
        monkeypatch.setattr(db_session, "_engine", db_session._engine)
        monkeypatch.setattr(db_session, "_session_factory", db_session._session_factory)
        monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{git_project.parent / 'retro-test.db'}")
        monkeypatch.setenv("SOVA_GITHUB_REPO", "owner/repo")
        monkeypatch.setenv("SOVA_GITHUB_USER", "")
        (git_project / "AGENTS.md").write_text("- **Late rule**: added after PR 7's review\n", encoding="utf-8")
        git(git_project, "add", "AGENTS.md")
        subprocess.run(
            ["git", "commit", "-q", "-m", "docs(docs): add a rule"],
            cwd=git_project,
            check=True,
            capture_output=True,
            env={**os.environ, "GIT_AUTHOR_DATE": self._RULE_ADDED, "GIT_COMMITTER_DATE": self._RULE_ADDED},
        )
        self.project, self.gh, self.provider = git_project, fake_gh, fake_provider

    async def _dispose_engines(self) -> None:
        """Dispose this project's engines in the loop that used them.

        A pooled aiosqlite connection left for a later loop is garbage collected unclosed, which surfaces as an
        unraisable warning in whichever test runs next.
        """
        for url in [u for u in db_session._engines if str(self.project.parent) in str(u)]:
            engine, _factory = db_session._engines.pop(url)
            await engine.dispose()

    def _run(self, coro: Any) -> Any:
        return asyncio.run(self._scoped(coro))

    def _invoke(self, *args: str) -> Any:
        real_run = asyncio.run
        with patch("sova.cli.commands.retro.asyncio.run", lambda coro: real_run(self._scoped(coro))):
            return runner.invoke(retro_app, list(args))

    async def _scoped(self, coro: Any) -> Any:
        try:
            return await coro
        finally:
            await self._dispose_engines()

    def _seed(self, *prs: tuple[int, datetime]) -> None:
        async def seed() -> None:
            for pr, start in prs:
                await _seed_runs(pr, start=start, project_dir=self.project)

        self._run(seed())

    def _rows(self) -> list[int]:
        async def rows() -> list[int]:
            async with await get_session(self.project) as session:
                return list((await session.execute(select(PrRetro.pr_number))).scalars())

        return self._run(rows())

    def test_record_reports_no_rule_in_force_and_exits_zero(self) -> None:
        self._seed((7, _T0))
        self.gh.respond_json("pr", "view", "7", payload={"state": "MERGED", "mergedAt": "2026-10-03T00:00:00Z"})

        result = self._invoke("record", "7", "--project", str(self.project))

        assert result.exit_code == 0, result.output
        assert "no rule was in force" in result.stdout
        assert self.provider.calls == [] and self._rows() == []

    def test_backfill_exits_zero_when_the_only_unrecorded_prs_have_no_rules(self) -> None:
        self._seed((7, _T0))
        self.gh.respond_json("pr", "list", payload=[{"number": 7, "mergedAt": "2026-10-03T00:00:00Z"}])

        result = self._invoke("backfill", "--project", str(self.project))

        assert result.exit_code == 0, result.output
        assert "failed 0" in result.stdout and "no rule in force 1" in result.stdout
        assert "$0.0000 ($0.0000 per PR)" in result.stdout
        assert self.provider.calls == [] and self._rows() == []

    def test_backfill_counts_no_rules_and_a_failure_in_their_own_buckets(self) -> None:
        self._seed((7, _T0), (11, _T0 + timedelta(days=45)))
        merged = [
            {"number": 7, "mergedAt": "2026-10-03T00:00:00Z"},
            {"number": 11, "mergedAt": "2026-11-17T00:00:00Z"},
        ]
        self.gh.respond_json("pr", "list", payload=merged)

        result = self._invoke("backfill", "--project", str(self.project))

        assert result.exit_code == 1
        assert "failed 1" in result.stdout and "no rule in force 1" in result.stdout
        # Only PR 11, reviewed after the rule was committed, reaches the classifier (whose reply is unparseable).
        assert len(self.provider.calls) == 1 and "#11" in result.stderr
        assert self._rows() == []


pytestmark = pytest.mark.usefixtures("migrated_db_from_template")
