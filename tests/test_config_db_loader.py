"""Tests for DB-backed configuration persistence (sova.config.db_loader)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from sova.config.db_loader import (
    TaskQueueConflictError,
    _save_config_to_db_sync,
    _save_with_immediate_lock,
    _save_within_transaction,
    _sqlite_file,
    _sync_url_for,
    _try_load_from_db,
    get_setting,
    load_hidden_issues,
    load_task_queue,
    merge_task_queue,
    remove_from_task_queue,
    save_setting,
    save_task_queue,
    set_issue_hidden,
)
from sova.config.loader import _apply_env_overrides, _deep_merge, _flatten_toml, _migrate_deprecated_keys, load_config
from sova.config.models import ProjectConfig
from sova.db.models import Base, ProjectSetting
from sova.db.session import get_session


@pytest.fixture
async def db_session():
    """In-memory SQLite session with project_settings table."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


class TestGetSetting:
    async def test_get_invalid_json(self, db_session: AsyncSession) -> None:
        db_session.add(ProjectSetting(key="bad", value="not json"))
        await db_session.flush()

        val = await get_setting(db_session, "bad")
        assert val is None

    async def test_get_on_missing_table(self) -> None:
        engine = create_async_engine("sqlite+aiosqlite:///:memory:")
        factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        async with factory() as session:
            val = await get_setting(session, "key")
        await engine.dispose()
        assert val is None


class TestDeepMerge:
    def test_basic_merge(self) -> None:
        base = {"a": 1, "b": 2}
        overrides = {"b": 3, "c": 4}
        assert _deep_merge(base, overrides) == {"a": 1, "b": 3, "c": 4}


class TestSyncUrlResolution:
    """``_sync_url_for`` + ``_sqlite_file``: the one resolution shared by reads and writes."""

    @staticmethod
    def _file(project_dir):
        return _sqlite_file(_sync_url_for(project_dir))

    def test_sqlite_file_env_url_wins_over_project_dir(self, monkeypatch, tmp_path) -> None:
        """Regression: a file URL was ignored, so load_config() lost every stored setting."""
        db_file = tmp_path / "elsewhere.db"
        monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{db_file}")
        assert self._file(tmp_path / "project") == db_file


class TestTryLoadFromDBSyncBridge:
    def test_returns_none_when_all_json_invalid(self, tmp_path, monkeypatch) -> None:
        """All rows have invalid JSON, returns None."""
        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)

        claude_dir = tmp_path / ".claude"
        claude_dir.mkdir()
        db_path = claude_dir / "sova.db"

        engine = create_engine(f"sqlite:///{db_path}")
        Base.metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(
                ProjectSetting.__table__.insert(),
                [{"key": "bad", "value": "not json"}],
            )
        engine.dispose()

        result = _try_load_from_db(tmp_path)
        assert result is None

    def test_removed_commit_pattern_keys_stored_in_the_db_or_env_do_not_fail_the_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1418 removed commit.owner_only_patterns and commit.ci_gated_patterns: old rows and env stay inert."""
        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        monkeypatch.setenv("SOVA_COMMIT_OWNER_ONLY_PATTERNS", '["owner"]')
        monkeypatch.setenv("SOVA_COMMIT_CI_GATED_PATTERNS", "not json at all")
        claude_dir = tmp_path / ".claude"
        claude_dir.mkdir()
        engine = create_engine(f"sqlite:///{claude_dir / 'sova.db'}")
        Base.metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(
                ProjectSetting.__table__.insert(),
                [
                    {"key": "github_repo", "value": '"user/repo"'},
                    {"key": "commit.owner_only_patterns", "value": '["requires manual"]'},
                    {"key": "commit.ci_gated_patterns", "value": "[]"},
                    {"key": "commit.pr_body_timeout", "value": "200"},
                ],
            )
        engine.dispose()

        config = load_config(tmp_path)

        assert config.github_repo == "user/repo"
        assert config.commit.pr_body_timeout == 200
        assert not hasattr(config.commit, "owner_only_patterns")
        assert not hasattr(config.commit, "ci_gated_patterns")

    def test_retired_hub_settings_stored_before_migration_053_are_read_as_absent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No warning on any load, not even for a malformed value, and nothing for the Settings page to show."""
        from sqlalchemy import create_engine
        from structlog.testing import capture_logs

        from sova.config.loader import invalidate_config_cache, load_config
        from sova.settings.store import get_grouped_settings

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        claude_dir = tmp_path / ".claude"
        claude_dir.mkdir()
        engine = create_engine(f"sqlite:///{claude_dir / 'sova.db'}")
        Base.metadata.create_all(engine)
        with engine.begin() as conn:
            conn.execute(
                ProjectSetting.__table__.insert(),
                [
                    {"key": "fleet.cache_ttl_seconds", "value": "60"},
                    {"key": "fleet.telemetry_window_days", "value": "0"},
                    {"key": "telemetry.hub_url", "value": "https://hub.example.com"},
                    {"key": "telemetry.hub_token", "value": '"secret"'},
                    {"key": "telemetry.machine_id", "value": '"m1"'},
                    # Never a registered setting: migration 053 deletes the whole section, so the reader skips it all.
                    {"key": "telemetry.unlisted", "value": "not json"},
                ],
            )
        engine.dispose()

        with capture_logs() as logs:
            for _ in range(2):
                invalidate_config_cache(tmp_path)
                assert load_config(tmp_path).fleet.cache_ttl_seconds == 60
        payload = get_grouped_settings(tmp_path)

        assert [entry for entry in logs if entry["log_level"] in ("warning", "error")] == []
        shown = [setting["key"] for group in payload["groups"] for setting in group["settings"]]
        shown += [row["key"] for row in payload["leftover"]]
        assert [key for key in shown if "telemetry" in key] == []


class TestFlattenTomlResourcesMigration:
    def test_migrates_resources_to_memory_guard(self) -> None:
        """Deprecated [resources] section migrated to memory_guard."""
        data = {
            "resources": {
                "memory_block_threshold_gb": 2,
                "memory_warn_threshold_gb": 4,
            }
        }
        result = _flatten_toml(data)
        assert result["memory_guard"]["block_threshold_gb"] == 2
        assert result["memory_guard"]["warn_threshold_gb"] == 4


class TestFlattenTomlRootLevelKeys:
    def test_filters_unknown_root_keys(self) -> None:
        data = {"github_repo": "user/repo", "unknown_custom_key": "ignored"}
        result = _flatten_toml(data)
        assert "unknown_custom_key" not in result


class TestApplyEnvOverrides:
    """A set ``SOVA_<SECTION>_<FIELD>`` beats a merged TOML/DB value for every section."""

    @staticmethod
    def _resolve(merged: dict[str, Any]) -> Any:
        _apply_env_overrides(merged)
        return ProjectConfig(**merged)

    def test_unlisted_section_field_beats_stored_value(self, monkeypatch) -> None:
        """Regression: SOVA_AGENT_MODEL was ignored whenever agent.model was stored."""
        monkeypatch.setenv("SOVA_AGENT_MODEL", "openai/gpt-6.1-sol")

        cfg = self._resolve({"agent": {"model": "claude-sonnet-5-5", "max_budget": 7}})
        assert cfg.agent.model == "openai/gpt-6.1-sol"
        assert cfg.agent.max_budget == 7

    def test_does_not_mutate_a_nested_stored_dict(self, monkeypatch) -> None:
        monkeypatch.setenv("SOVA_REVIEW_PANEL_ENABLED", "true")
        panel = {"enabled": False, "line_proximity": 5}
        review = {"panel": panel}
        merged: dict[str, Any] = {"review": review}
        _apply_env_overrides(merged)
        assert panel == {"enabled": False, "line_proximity": 5}
        assert review == {"panel": panel}
        assert merged["review"]["panel"] == {"line_proximity": 5}


class TestMigrateDeprecatedKeys:
    def test_migrates_no_ai_coauthor(self) -> None:
        """commit.no_ai_coauthor migrated to commit.ai_coauthor (inverted)."""
        flat: dict[str, Any] = {"commit": {"no_ai_coauthor": True}}
        _migrate_deprecated_keys(flat)
        assert flat["commit"]["ai_coauthor"] is False
        assert "no_ai_coauthor" not in flat["commit"]

    def test_drops_dead_pipeline_retry_fields(self) -> None:
        """pipeline.max_retries/retry_delay_seconds are silently dropped (auto-retry system removed)."""
        flat: dict[str, Any] = {"pipeline": {"max_retries": 3, "retry_delay_seconds": 10, "auto_handoff": False}}
        _migrate_deprecated_keys(flat)
        assert flat == {"pipeline": {"auto_handoff": False}}

    def test_hub_telemetry_settings_in_toml_are_dropped(self, tmp_path: Path) -> None:
        """Otherwise the first load would store them in a new database, after migration 053 has already run there."""
        from sova.config.loader import toml_layer

        (tmp_path / "sova.toml").write_text(
            '[telemetry]\nhub_url = "https://hub.example.com"\n\n'
            "[fleet]\ntelemetry_window_days = 30\ncache_ttl_seconds = 60\n",
            encoding="utf-8",
        )
        assert toml_layer(tmp_path) == {"fleet": {"cache_ttl_seconds": 60}}


class TestSaveTaskQueueInvalidation:
    @staticmethod
    def _session() -> MagicMock:
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        session.begin = MagicMock(return_value=session)
        return session

    async def test_successful_write_invalidates_the_project(self, tmp_path: Path) -> None:
        with (
            patch("sova.config.db_loader.get_session", AsyncMock(return_value=self._session())),
            patch("sova.config.db_loader.save_setting", AsyncMock()),
            patch("sova.config.db_loader.invalidate_config_cache") as invalidate,
        ):
            await save_task_queue(tmp_path, [1, 2])
        invalidate.assert_called_once_with(tmp_path)


class TestLoadTaskQueue:
    @staticmethod
    async def _load(stored: Any) -> list[int]:
        with (
            patch("sova.config.db_loader.get_session", new=AsyncMock(return_value=MagicMock())),
            patch("sova.config.db_loader.get_setting", new=AsyncMock(return_value=stored)),
        ):
            return await load_task_queue(None)

    async def test_valid_queue_is_returned(self) -> None:
        assert await self._load([3, 1, 2]) == [3, 1, 2]

    @pytest.mark.parametrize(
        "stored",
        [
            pytest.param(None, id="unset"),
            pytest.param("not a list", id="not a list"),
            pytest.param([1, -2], id="negative"),
            pytest.param([0], id="zero"),
            pytest.param([True, 2], id="bool is not an issue number"),
        ],
    )
    async def test_malformed_queue_is_empty(self, stored: Any) -> None:
        assert await self._load(stored) == []


class TestSyncSaveWithoutSettingsTable:
    """A database that predates project_settings is skipped, not failed."""

    @pytest.fixture
    def bare_engine(self, tmp_path: Path):
        engine = create_engine(f"sqlite:///{tmp_path / 'bare.db'}")
        yield engine
        engine.dispose()

    def test_immediate_lock_save_returns_when_table_missing(self, bare_engine: Any) -> None:
        assert _save_with_immediate_lock(bare_engine, {}, {"github_repo": "a/b"}) is None

    def test_transaction_save_returns_when_table_missing(self, bare_engine: Any) -> None:
        assert _save_within_transaction(bare_engine, {}, {"github_repo": "a/b"}) is None

    def test_sync_save_swallows_an_engine_failure(self, tmp_path: Path) -> None:
        (tmp_path / ".claude").mkdir()
        (tmp_path / ".claude" / "sova.db").write_bytes(b"")
        with patch("sqlalchemy.create_engine", side_effect=RuntimeError("boom")):
            assert _save_config_to_db_sync(tmp_path, {"github_repo": "a/b"}) is None


@pytest.mark.usefixtures("reset_db_rows")
class TestRemoveFromTaskQueue:
    """Pruning removes only what it is told to, keeps the order, and writes only on a change."""

    async def test_issue_never_in_the_queue_leaves_it_untouched_and_unsaved(self, tmp_path: Path) -> None:
        await save_task_queue(tmp_path, [1, 2])
        with patch("sova.config.db_loader.save_task_queue", AsyncMock()) as save:
            assert await remove_from_task_queue(tmp_path, [99]) == []
        save.assert_not_awaited()
        assert await load_task_queue(tmp_path) == [1, 2]

    async def test_malformed_entry_does_not_crash_and_is_kept(self, tmp_path: Path) -> None:
        await save_task_queue(tmp_path, [1, "oops", None, 2])  # type: ignore[list-item]

        assert await remove_from_task_queue(tmp_path, [2]) == [2]

        async with await get_session(project_dir=tmp_path) as session:
            assert await get_setting(session, "supervisor.task_queue") == [1, "oops", None]

    async def test_unset_queue_is_a_noop(self, tmp_path: Path) -> None:
        assert await remove_from_task_queue(tmp_path, [1]) == []


def _racing_get_session(concurrent_queues: list[list[int]]) -> Any:
    """A ``get_session`` that saves the next of ``concurrent_queues`` just before each queue write session.

    ``_swap_task_queue()`` opens a read session, then a write session; a save landing before the write is what
    another process writing between the two looks like.
    """
    calls = 0

    async def racing(**kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls % 2 == 0 and concurrent_queues:
            async with await get_session(**kwargs) as session, session.begin():
                await save_setting(session, "supervisor.task_queue", concurrent_queues.pop(0))
        return await get_session(**kwargs)

    return racing


@pytest.mark.usefixtures("reset_db_rows")
class TestTaskQueueCompareAndSwap:
    """A queue write computed from a stale read is rebuilt on the stored queue, never saved over it."""

    async def test_based_on_save_creates_an_unset_queue(self, tmp_path: Path) -> None:
        assert await save_task_queue(tmp_path, [5], based_on=[]) == [5]
        assert await load_task_queue(tmp_path) == [5]

    async def test_a_concurrent_first_write_of_an_unset_queue_is_kept(self, tmp_path: Path) -> None:
        with patch("sova.config.db_loader.get_session", _racing_get_session([[9]])):
            saved = await save_task_queue(tmp_path, [5], based_on=[])

        assert saved == [5, 9]
        assert await load_task_queue(tmp_path) == [5, 9]

    async def test_no_issue_id_removes_nothing_and_reads_nothing(self, tmp_path: Path) -> None:
        with patch("sova.config.db_loader.get_session", AsyncMock()) as session:
            assert await remove_from_task_queue(tmp_path, ["7"]) == []  # type: ignore[list-item]
        session.assert_not_awaited()

    async def test_every_swap_lost_raises_and_saves_nothing_of_its_own(self, tmp_path: Path) -> None:
        await save_task_queue(tmp_path, [1, 2])
        concurrent = [[1, 2, 100 + n] for n in range(8)]

        with (
            patch("sova.config.db_loader.get_session", _racing_get_session(concurrent)),
            pytest.raises(TaskQueueConflictError),
        ):
            await remove_from_task_queue(tmp_path, [1])

        assert await load_task_queue(tmp_path) == [1, 2, 107]

    @pytest.mark.parametrize(
        ("stored", "concurrent", "saved"),
        [
            pytest.param([1, 2], [], True, id="unchanged"),
            pytest.param(None, [], False, id="never-saved"),
            pytest.param([2, 1], [], False, id="reordered"),
            pytest.param([1, 2, 3], [], False, id="grown"),
            pytest.param([1, 2], [[1, 2, 9]], False, id="written-between-read-and-write"),
        ],
    )
    async def test_an_expected_queue_is_replaced_whole_or_not_at_all(
        self, tmp_path: Path, stored: list[int] | None, concurrent: list[list[int]], saved: bool
    ) -> None:
        if stored is not None:
            await save_task_queue(tmp_path, stored)
        left = concurrent[-1] if concurrent else stored or []

        with patch("sova.config.db_loader.get_session", _racing_get_session(list(concurrent))):
            if saved:
                assert await save_task_queue(tmp_path, [7, 2], based_on=[1, 2], expected=[1, 2]) == [7, 2]
            else:
                with pytest.raises(TaskQueueConflictError):
                    await save_task_queue(tmp_path, [7, 2], based_on=[1, 2], expected=[1, 2])

        assert await load_task_queue(tmp_path) == ([7, 2] if saved else left)

    async def test_an_unset_queue_is_an_expected_empty_one(self, tmp_path: Path) -> None:
        assert await save_task_queue(tmp_path, [5], expected=[]) == [5]
        assert await load_task_queue(tmp_path) == [5]

        await save_task_queue(tmp_path, [0])
        assert await load_task_queue(tmp_path) == [], "a malformed queue reads as an empty one"
        with pytest.raises(TaskQueueConflictError):
            await save_task_queue(tmp_path, [5], expected=[])

    @pytest.mark.parametrize("raw", ["not json", '{"1": 1}'])
    async def test_unreadable_stored_queue_is_replaced_by_a_based_on_save(self, tmp_path: Path, raw: str) -> None:
        async with await get_session(project_dir=tmp_path) as session, session.begin():
            session.add(ProjectSetting(key="supervisor.task_queue", value=raw))

        with pytest.raises(TaskQueueConflictError):
            await save_task_queue(tmp_path, [3], based_on=[3], expected=[])
        assert await save_task_queue(tmp_path, [3], based_on=[3]) == [3]
        assert await load_task_queue(tmp_path) == [3]


class TestMergeTaskQueue:
    def test_concurrent_addition_is_appended(self) -> None:
        assert merge_task_queue([1, 2, 8], [1, 2], [2, 1]) == [2, 1, 8]


@pytest.mark.usefixtures("reset_db_rows")
class TestHiddenIssues:
    @staticmethod
    async def _stored(project_dir: Path) -> Any:
        async with await get_session(project_dir=project_dir) as session:
            return await get_setting(session, "dashboard.hidden_issues")

    async def test_hide_and_unhide_are_idempotent_and_persist(self, tmp_path: Path) -> None:
        assert await set_issue_hidden(tmp_path, 5, hidden=True) == [5]
        assert await set_issue_hidden(tmp_path, 5, hidden=True) == [5]
        assert await set_issue_hidden(tmp_path, 7, hidden=False) == [5]
        assert await self._stored(tmp_path) == [5]
        assert await set_issue_hidden(tmp_path, 5, hidden=False) == []
        assert await self._stored(tmp_path) == []

    async def test_unreadable_stored_value_is_replaced(self, tmp_path: Path) -> None:
        async with await get_session(project_dir=tmp_path) as session, session.begin():
            session.add(ProjectSetting(key="dashboard.hidden_issues", value="not json"))

        assert await set_issue_hidden(tmp_path, 4, hidden=True) == [4]

    async def test_a_list_set_in_toml_is_read_when_the_database_has_none(self, tmp_path: Path) -> None:
        (tmp_path / "sova.toml").write_text("[dashboard]\nhidden_issues = [12, 13]\n", encoding="utf-8")

        assert await load_hidden_issues(tmp_path) == [12, 13]
