"""Tests for sova.oversight.analysis: LLM analysis of oversight snapshots."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from structlog.testing import capture_logs

from sova.db.models import Base, OversightFinding, OversightRun, OversightRunStatus
from sova.llm.models import LLMResult
from sova.oversight.analysis import (
    _build_prompt,
    _clamp,
    _finding_from_dict,
    _parse_findings,
    _persist_findings,
    _serialize_snapshot,
    _truncate_projects,
    analyze_snapshot,
    compute_fingerprint,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def db_session():
    """Provide an in-memory SQLite DB with schema."""
    engine = create_async_engine("sqlite+aiosqlite://", echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def _mock_get_session(**kwargs):
        return factory()

    # Every oversight module binds get_session at module scope, so each binding is patched.
    with (
        patch("sova.oversight.analysis.get_session", side_effect=_mock_get_session),
        patch("sova.oversight.actions.get_session", side_effect=_mock_get_session),
        patch("sova.oversight.agent.get_session", side_effect=_mock_get_session),
    ):
        yield factory

    await engine.dispose()


def _make_provider(response_text: str) -> AsyncMock:
    """Create a mock LLM provider that returns the given text."""
    provider = AsyncMock()
    result = LLMResult(text=response_text, model="test")
    provider.invoke = AsyncMock(return_value=result)
    return provider


# ---------------------------------------------------------------------------
# _serialize_snapshot tests
# ---------------------------------------------------------------------------


class TestSerializeSnapshot:
    def test_none_returns_empty_obj(self) -> None:
        assert _serialize_snapshot(None) == "{}"

    def test_object_with_to_dict(self) -> None:
        class FakeSnapshot:
            def to_dict(self):
                return {"key": "value"}

        result = _serialize_snapshot(FakeSnapshot())
        assert '"key": "value"' in result

    def test_truncation_removes_issues(self) -> None:
        data = {
            "projects": [
                {
                    "slug": "big-project",
                    "open_issues": [{"number": i, "title": f"Issue {i}"} for i in range(100)],
                    "open_prs": [{"number": i, "title": f"PR {i}"} for i in range(100)],
                }
            ]
        }
        result = _serialize_snapshot(data, max_chars=500)
        assert len(result) <= 500

    def test_fallback_string(self) -> None:
        result = _serialize_snapshot(42)
        assert '"raw": "42"' in result


# ---------------------------------------------------------------------------
# _build_prompt tests
# ---------------------------------------------------------------------------


class TestBuildPrompt:
    def test_empty_persona_uses_default(self) -> None:
        prompt = _build_prompt("", '{"projects": []}')
        assert "operations analyst" in prompt


# ---------------------------------------------------------------------------
# _parse_findings tests
# ---------------------------------------------------------------------------


class TestParseFindings:
    def test_empty_array(self) -> None:
        assert _parse_findings("[]") == []

    def test_markdown_code_fence(self) -> None:
        text = '```json\n[{"title": "Fenced", "scope": "global"}]\n```'
        result = _parse_findings(text)
        assert len(result) == 1
        assert result[0]["title"] == "Fenced"

    def test_non_array_raises(self) -> None:
        with pytest.raises(TypeError, match="Expected JSON array"):
            _parse_findings('{"title": "not an array"}')


# ---------------------------------------------------------------------------
# _clamp tests
# ---------------------------------------------------------------------------


class TestClamp:
    def test_within_range(self) -> None:
        assert _clamp(0.5, 0.0, 1.0) == 0.5


# ---------------------------------------------------------------------------
# _finding_from_dict tests
# ---------------------------------------------------------------------------


class TestFindingFromDict:
    def test_valid_finding(self) -> None:
        d = {
            "title": "High failure rate",
            "scope": "project",
            "severity": "warning",
            "description": "Too many failures",
            "recommendation": "Investigate CI",
            "confidence": 0.8,
            "project_slug": "my-project",
        }
        finding = _finding_from_dict(d, "run-123")
        assert finding is not None
        assert finding.title == "High failure rate"
        assert finding.scope == "project"
        assert finding.severity == "warning"
        assert finding.confidence == 0.8
        assert finding.run_id == "run-123"
        assert finding.dismissed is False
        assert finding.github_issue_number is None

    def test_missing_scope_returns_none(self) -> None:
        assert _finding_from_dict({"title": "Test"}, "run-123") is None

    def test_invalid_confidence_uses_default(self) -> None:
        finding = _finding_from_dict({"title": "T", "scope": "global", "confidence": "not a number"}, "run-123")
        assert finding is not None
        assert finding.confidence == 0.5

    def test_long_title_truncated(self) -> None:
        finding = _finding_from_dict({"title": "A" * 500, "scope": "global"}, "run-123")
        assert finding is not None
        assert len(finding.title) == 300


# ---------------------------------------------------------------------------
# analyze_snapshot integration tests
# ---------------------------------------------------------------------------


class TestAnalyzeSnapshot:
    @pytest.mark.asyncio
    async def test_invalid_json_returns_error(self, db_session) -> None:
        provider = _make_provider("this is not json")

        async with db_session() as session:
            async with session.begin():
                session.add(OversightRun(id="run-3", status="running", cycle_number=1))

        result, error = await analyze_snapshot({"projects": []}, "run-3", "", provider)
        assert result == []
        assert error is not None
        assert "partial" in error

    @pytest.mark.asyncio
    async def test_deduplication(self, db_session) -> None:
        # Pre-seed a finding with the same title
        async with db_session() as session:
            async with session.begin():
                session.add(OversightRun(id="old-run", status="done", cycle_number=1))
                session.add(
                    OversightFinding(
                        run_id="old-run",
                        title="Existing finding",
                        scope="global",
                        fingerprint=compute_fingerprint("Existing finding", "global", ""),
                    )
                )

        async with db_session() as session:
            async with session.begin():
                session.add(OversightRun(id="run-4", status="running", cycle_number=2))

        findings_json = json.dumps(
            [
                {"title": "Existing finding", "scope": "global"},
                {"title": "New finding", "scope": "project", "project_slug": "test"},
            ]
        )
        provider = _make_provider(findings_json)

        result, error = await analyze_snapshot({"projects": []}, "run-4", "", provider)

        # Only the new finding should be persisted
        assert error is None
        assert len(result) == 1
        assert result[0].title == "New finding"

        # Verify exactly one new row was persisted (the duplicate was skipped)
        async with db_session() as session:
            stmt = select(OversightFinding).where(OversightFinding.run_id == "run-4")
            rows = (await session.execute(stmt)).scalars().all()
            assert len(rows) == 1
            assert rows[0].title == "New finding"

            # Verify total DB state: 2 findings across both runs
            all_stmt = select(OversightFinding)
            all_findings = (await session.execute(all_stmt)).scalars().all()
            assert len(all_findings) == 2
            titles = {f.title for f in all_findings}
            assert titles == {"Existing finding", "New finding"}

    @pytest.mark.asyncio
    async def test_llm_exception_returns_error(self, db_session) -> None:
        provider = AsyncMock()
        provider.invoke = AsyncMock(side_effect=RuntimeError("LLM down"))

        async with db_session() as session:
            async with session.begin():
                session.add(OversightRun(id="run-5", status="running", cycle_number=1))

        result, error = await analyze_snapshot({"projects": []}, "run-5", "", provider)
        assert result == []
        assert error is not None
        assert "partial" in error

    @pytest.mark.asyncio
    async def test_skips_invalid_entries(self, db_session) -> None:
        findings_json = json.dumps(
            [
                {"title": "Valid", "scope": "global"},
                {"no_title": True},
                "not a dict",
                {"title": "Also valid", "scope": "project", "project_slug": "x"},
            ]
        )
        provider = _make_provider(findings_json)

        async with db_session() as session:
            async with session.begin():
                session.add(OversightRun(id="run-6", status="running", cycle_number=1))

        result, error = await analyze_snapshot({"projects": []}, "run-6", "", provider)
        assert error is None
        assert len(result) == 2
        assert result[0].title == "Valid"
        assert result[1].title == "Also valid"


# ---------------------------------------------------------------------------
# OversightAgent._analyze wiring test
# ---------------------------------------------------------------------------


@pytest.fixture
def _stub_start_run():
    """Keep ``_start_run`` off the DB in tests that stub ``_record_run``.

    Otherwise each cycle opens a file-backed engine under the fake home that no
    fixture disposes (the ``reset_db_rows`` leak).
    """
    with patch("sova.oversight.agent.OversightAgent._start_run", new_callable=AsyncMock):
        yield


# ---------------------------------------------------------------------------
# OversightFinding model test
# ---------------------------------------------------------------------------


class TestOversightFindingModel:
    def test_model_fields(self) -> None:
        finding = OversightFinding(
            run_id="abc-123",
            title="Test finding",
            scope="global",
            severity="warning",
            confidence=0.9,
            dismissed=False,
        )
        assert finding.run_id == "abc-123"
        assert finding.title == "Test finding"
        assert finding.scope == "global"
        assert finding.severity == "warning"
        assert finding.confidence == 0.9
        assert finding.dismissed is False
        assert finding.github_issue_number is None


# ---------------------------------------------------------------------------
# Migration test
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _truncate_projects tests
# ---------------------------------------------------------------------------


class TestTruncateProjects:
    def test_non_dict_project_skipped(self) -> None:
        data: dict = {"projects": ["not a dict", {"slug": "a", "open_issues": [1, 2]}]}
        _truncate_projects(data)
        assert data["projects"][0] == "not a dict"
        assert data["projects"][1]["open_issues"] == []


# ---------------------------------------------------------------------------
# _serialize_snapshot hard truncation
# ---------------------------------------------------------------------------


class TestSerializeSnapshotHardTruncate:
    def test_hard_truncate_when_still_too_large(self) -> None:
        """When truncation of projects is not enough, hard-truncate the text."""
        data = {"large_field": "x" * 200}
        result = _serialize_snapshot(data, max_chars=50)
        assert len(result) == 50


# ---------------------------------------------------------------------------
# _finding_from_dict edge cases
# ---------------------------------------------------------------------------


class TestFindingFromDictEdgeCases:
    def test_invalid_severity_falls_back(self) -> None:
        finding = _finding_from_dict({"title": "T", "scope": "global", "severity": "bogus"}, "r")
        assert finding is not None
        assert finding.severity == "info"

    def test_invalid_scope_falls_back(self) -> None:
        finding = _finding_from_dict({"title": "T", "scope": "unknown"}, "r")
        assert finding is not None
        assert finding.scope == "project"

    def test_project_slug_truncated(self) -> None:
        finding = _finding_from_dict({"title": "T", "scope": "global", "project_slug": "a" * 200}, "r")
        assert finding is not None
        assert len(finding.project_slug) == 100


# ---------------------------------------------------------------------------
# _persist_findings error path
# ---------------------------------------------------------------------------


class TestPersistFindings:
    @pytest.mark.asyncio
    async def test_persist_failure_returns_zero(self) -> None:
        finding = OversightFinding(
            run_id="run-x",
            title="Will fail",
            scope="global",
        )

        async def _failing_session(**kwargs):
            raise RuntimeError("DB unavailable")

        with patch("sova.oversight.analysis.get_session", side_effect=_failing_session):
            result = await _persist_findings([finding], "run-x")
        assert result == 0


# ---------------------------------------------------------------------------
# analyze_snapshot edge cases
# ---------------------------------------------------------------------------


class TestAnalyzeSnapshotEdgeCases:
    @pytest.mark.asyncio
    async def test_dedup_query_failure_still_works(self, db_session) -> None:
        """When dedup query fails, analysis proceeds without dedup."""
        findings_json = json.dumps([{"title": "Finding", "scope": "global"}])
        provider = _make_provider(findings_json)

        async with db_session() as session:
            async with session.begin():
                session.add(OversightRun(id="run-dq", status="running", cycle_number=1))

        # Patch _load_recent_fingerprints to simulate DB failure during dedup
        with patch(
            "sova.oversight.analysis._load_recent_fingerprints",
            side_effect=RuntimeError("DB down"),
        ):
            result, error = await analyze_snapshot({"projects": []}, "run-dq", "", provider)

        assert error is None
        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_persistence_failure_returns_partial(self, db_session) -> None:
        """When findings exist but persistence fails, return partial error."""
        findings_json = json.dumps([{"title": "Persist fail", "scope": "global"}])
        provider = _make_provider(findings_json)

        async with db_session() as session:
            async with session.begin():
                session.add(OversightRun(id="run-pf", status="running", cycle_number=1))

        with patch("sova.oversight.analysis._persist_findings", return_value=0):
            result, error = await analyze_snapshot({"projects": []}, "run-pf", "", provider)

        assert result == []
        assert error is not None
        assert "persist failed" in error


# ---------------------------------------------------------------------------
# OversightAgent unit tests
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_stub_start_run")
class TestOversightAgentUnit:
    def test_determine_outcome_done(self) -> None:
        from sova.oversight.agent import OversightAgent

        status, err = OversightAgent._determine_outcome({"data": 1}, None)
        assert status == OversightRunStatus.DONE
        assert err is None

    def test_determine_outcome_analysis_error(self) -> None:
        from sova.oversight.agent import OversightAgent

        status, err = OversightAgent._determine_outcome({"data": 1}, "some error")
        assert status == OversightRunStatus.ERROR
        assert err == "some error"

    def test_get_system_prompt_empty(self) -> None:
        from sova.config.models import OversightConfig
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(config=OversightConfig())
        assert agent.get_system_prompt() == ""

    def test_get_system_prompt_with_persona(self) -> None:
        from sova.config.models import OversightConfig
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(config=OversightConfig())
        agent._persona = "Be strict about failures"
        prompt = agent.get_system_prompt()
        assert "Be strict about failures" in prompt
        assert "Operations Persona" in prompt

    @pytest.mark.asyncio
    async def test_record_error_safe_swallows_exception(self) -> None:
        from sova.config.models import OversightConfig
        from sova.oversight.agent import OversightAgent

        agent = OversightAgent(config=OversightConfig())

        async def _failing_record(*args, **kwargs):
            raise SQLAlchemyError("DB exploded")

        with patch.object(agent, "_record_run", side_effect=_failing_record):
            from datetime import datetime, timezone

            with capture_logs() as logs:
                await agent._record_error_safe("r1", 1, 100, datetime.now(timezone.utc), "test error")

        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["oversight.error_record_failed"]


# ---------------------------------------------------------------------------
# Migration test
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Fingerprint migration test
# ---------------------------------------------------------------------------


class TestComputeFingerprint:
    """Tests for compute_fingerprint()."""

    def test_basic(self) -> None:
        fp = compute_fingerprint("CPU at 85%", "global", "")
        assert isinstance(fp, str)
        assert len(fp) == 16


class TestConfigReload:
    """Tests for OversightAgent config hot-reload."""

    def test_reload_config_returns_config(self) -> None:
        from sova.config.models import OversightConfig
        from sova.oversight.agent import OversightAgent

        cfg = OversightConfig(enabled=True)
        agent = OversightAgent(config=cfg)
        result = agent.reload_config()
        assert isinstance(result, OversightConfig)

    def test_reload_config_falls_back_on_error(self) -> None:
        from sova.config.models import OversightConfig
        from sova.oversight.agent import OversightAgent

        cfg = OversightConfig(enabled=True, wake_interval_minutes=60)
        agent = OversightAgent(config=cfg)

        with patch("sova.oversight.agent.load_config", side_effect=RuntimeError("boom")):
            result = agent._reload_config()

        assert result is cfg
        assert result.wake_interval_minutes == 60


class TestFingerprintCrossCheck:
    """Tests for _find_existing_issue_by_fingerprint in actions."""

    @pytest.mark.asyncio
    async def test_returns_none_when_no_match(self) -> None:
        from sova.oversight.actions import _find_existing_issue_by_fingerprint

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.first.return_value = None
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        with patch("sova.oversight.actions.get_session", return_value=mock_session):
            result = await _find_existing_issue_by_fingerprint("abc123")
            assert result is None
        mock_session.execute.assert_awaited_once()


async def test_analyze_snapshot_shares_one_timeout_between_both_attempts() -> None:
    """A 401 and the retry after it end within analysis_timeout together: the cycle lock is held meanwhile."""
    import asyncio

    from sova.llm.errors import CredentialRejectedError

    async def _slow_rejection(*_args: object, **_kwargs: object) -> None:
        await asyncio.sleep(0.05)
        raise CredentialRejectedError("401")

    async def _never_answers(*_args: object, **_kwargs: object) -> None:
        await asyncio.sleep(30)

    rejected, rebuilt = MagicMock(), MagicMock()
    rejected.invoke = _slow_rejection
    rebuilt.invoke = AsyncMock(side_effect=_never_answers)
    with patch("sova.llm.client.rebuild_rejected_provider", AsyncMock(return_value=rebuilt)):
        findings, error = await analyze_snapshot({}, "run-1", "", rejected, analysis_timeout=0.3)  # type: ignore[arg-type]
    rebuilt.invoke.assert_awaited_once()
    assert findings == []
    assert error == "partial: analysis timed out after 0.3s"
