"""Tests for the load_config() cache and the sync database URL derivation (issue #1380)."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest
from sqlalchemy import create_engine

from sova.config import db_loader, loader
from sova.config.db_loader import (
    UnsupportedDatabaseError,
    _async_to_sync_url,
    _try_load_from_db,
    config_fingerprint,
    touch_settings_stamp,
)
from sova.config.loader import invalidate_config_cache, load_config
from sova.db.models import Base, ProjectSetting

REPO_ROOT = Path(__file__).resolve().parent.parent
SECRET = "hunter2-secret"


def _make_db(db_path: Path, rows: dict[str, str]) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(ProjectSetting.__table__.delete())
        conn.execute(ProjectSetting.__table__.insert(), [{"key": k, "value": v} for k, v in rows.items()])
    engine.dispose()


class TestAsyncToSyncUrl:
    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("ssl=require", {"sslmode": "require"}),
            ("ssl=true", {"sslmode": "require"}),
            ("ssl=false", {"sslmode": "disable"}),
            ("ssl=verify-full", {"sslmode": "verify-full"}),
            ("ssl=require&sslmode=verify-ca", {"sslmode": "verify-ca"}),
            ("prepared_statement_cache_size=0", {}),
            ("prepared_statement_name_func=f&statement_cache_size=0", {}),
            (
                "ssl=require&prepared_statement_cache_size=0&application_name=sova",
                {"sslmode": "require", "application_name": "sova"},
            ),
            ("sslmode=require&connect_timeout=5", {"sslmode": "require", "connect_timeout": "5"}),
        ],
    )
    def test_asyncpg_query_is_rewritten_for_libpq(self, query: str, expected: dict, monkeypatch) -> None:
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        url = _async_to_sync_url(f"postgresql+asyncpg://u:pw@host/db?{query}")
        assert dict(url.query) == expected

    def test_untranslatable_ssl_value_names_parameter_not_url(self, monkeypatch) -> None:
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        with pytest.raises(UnsupportedDatabaseError) as exc_info:
            _async_to_sync_url(f"postgresql+asyncpg://u:{SECRET}@host/db?ssl=%2Fpath%2Fto%2Fctx")
        assert "'ssl'" in str(exc_info.value)
        assert SECRET not in str(exc_info.value)
        assert "/path/to/ctx" not in str(exc_info.value)

    def test_sqlite_query_is_left_alone(self) -> None:
        assert dict(_async_to_sync_url("sqlite+aiosqlite:///tmp/x.db?ssl=require").query) == {"ssl": "require"}

    def test_invalid_url_does_not_leak_it(self) -> None:
        with pytest.raises(UnsupportedDatabaseError) as exc_info:
            _async_to_sync_url(f"not a url {SECRET}")
        assert SECRET not in str(exc_info.value)


class TestEnvUrlReadsSameDatabaseAsWrites:
    def test_unsupported_dialect_warns_once_and_falls_back(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("SOVA_DATABASE_URL", f"mysql+aiomysql://user:{SECRET}@host/db")
        messages: list[str] = []
        monkeypatch.setattr(db_loader.log, "error", messages.append)
        assert _try_load_from_db(tmp_path) is None
        assert _try_load_from_db(tmp_path) is None
        assert len(messages) == 1
        assert SECRET not in messages[0]
        assert load_config(tmp_path).base_branch == "main"

    async def test_update_config_refuses_unreadable_database(self, tmp_path, monkeypatch) -> None:
        from sova.settings.store import update_config, update_config_many

        monkeypatch.setenv("SOVA_DATABASE_URL", f"mysql+aiomysql://user:{SECRET}@host/db")
        single = await update_config(tmp_path, key="base_branch", value="develop")
        many = await update_config_many(tmp_path, {"base_branch": "develop"})
        for result in (single, many):
            assert result["unreadable_database"] is True
            assert SECRET not in result["error"]


class TestEngineKwargs:
    def test_postgres_gets_the_short_default_connect_timeout(self) -> None:
        kwargs = db_loader._engine_kwargs(db_loader.make_url("postgresql+psycopg://u:pw@host/db"))
        assert kwargs == {"connect_args": {"connect_timeout": db_loader.PG_CONNECT_TIMEOUT_S}}

    def test_explicit_connect_timeout_in_the_url_is_not_replaced(self) -> None:
        kwargs = db_loader._engine_kwargs(db_loader.make_url("postgresql+psycopg://u:pw@host/db?connect_timeout=30"))
        assert "connect_timeout" not in kwargs.get("connect_args", {})

    def test_sqlite_keeps_its_thread_and_lock_settings(self) -> None:
        kwargs = db_loader._engine_kwargs(db_loader.make_url("sqlite:///x.db"))
        assert kwargs == {"connect_args": {"check_same_thread": False, "timeout": 5}}


class TestConfigCache:
    def _project(self, tmp_path: Path, monkeypatch, rows: dict[str, str] | None = None) -> Path:
        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        project = tmp_path / "proj"
        _make_db(project / ".claude" / "sova.db", rows or {"base_branch": '"one"'})
        return project

    def test_invalidate_touches_the_stamp_for_other_processes(self, tmp_path, monkeypatch) -> None:
        project = self._project(tmp_path, monkeypatch)
        before = config_fingerprint(project.resolve())
        invalidate_config_cache(project)
        assert config_fingerprint(project.resolve()) != before
        assert (project / ".claude" / "sova.db.settings-stamp").is_file()

    def test_projects_have_separate_entries(self, tmp_path, monkeypatch) -> None:
        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        a, b = tmp_path / "a", tmp_path / "b"
        _make_db(a / ".claude" / "sova.db", {"base_branch": '"alpha"'})
        _make_db(b / ".claude" / "sova.db", {"base_branch": '"beta"'})
        assert load_config(a).base_branch == "alpha"
        assert load_config(b).base_branch == "beta"
        assert load_config(a).base_branch == "alpha"

    def test_failed_read_with_entry_retries_once_per_window(self, tmp_path, monkeypatch) -> None:
        project = self._project(tmp_path, monkeypatch)
        assert load_config(project).base_branch == "one"
        _make_db(project / ".claude" / "sova.db", {"base_branch": '"changed-value"'})
        touch_settings_stamp(project.resolve())
        engines: list[int] = []

        def locked(*args, **kwargs):
            engines.append(1)
            raise RuntimeError("database is locked")

        clock = [1000.0]
        monkeypatch.setattr(loader.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr("sqlalchemy.create_engine", locked)
        warnings: list[str] = []
        monkeypatch.setattr(loader.log, "warning", lambda event, **kw: warnings.append(event))
        for _ in range(4):
            assert load_config(project).base_branch == "one"
        assert len(engines) == 1
        assert len(warnings) == 1
        clock[0] += db_loader.DB_FAILURE_BACKOFF_S + 1
        assert load_config(project).base_branch == "one"
        assert len(engines) == 2

    def test_stored_settings_unavailable_tells_a_degraded_load_from_a_good_one(self, tmp_path, monkeypatch) -> None:
        """A load that served the non-DB layers reads stored overrides as defaults; a caller must be able to tell."""
        project = self._project(tmp_path, monkeypatch)
        assert loader.stored_settings_unavailable(project) is False  # nothing cached yet
        good = load_config(project)
        assert good.base_branch == "one"
        assert good.lacks_stored_settings is False
        assert loader.stored_settings_unavailable(project) is False

        invalidate_config_cache(project)

        def locked(*args, **kwargs):
            raise RuntimeError("database is locked")

        monkeypatch.setattr("sqlalchemy.create_engine", locked)
        degraded = load_config(project)
        assert degraded.base_branch == "main"
        assert loader.stored_settings_unavailable(project) is True
        # Carried by the object, so a later cache invalidation cannot change the answer for this load.
        invalidate_config_cache(project)
        assert degraded.lacks_stored_settings is True
        assert load_config(project).lacks_stored_settings is True
        assert load_config(project).lacks_stored_settings is True  # served from the degraded cache entry

    def test_remote_database_with_toml_costs_one_engine_per_miss(self, tmp_path, monkeypatch) -> None:
        """The SQLite-only auto-migration must not open extra connections on PostgreSQL."""
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql+asyncpg://u:pw@127.0.0.1:1/db")
        monkeypatch.setattr(db_loader, "_warned_once", set())
        invalidate_config_cache()
        (tmp_path / "sova.toml").write_text('[project]\ngithub_repo = "a/b"\n', encoding="utf-8")
        engines: list[int] = []

        def counting(*args, **kwargs):
            engines.append(1)
            raise RuntimeError("unreachable")

        monkeypatch.setattr("sqlalchemy.create_engine", counting)
        assert load_config(tmp_path).github_repo == "a/b"
        assert len(engines) == 1

    def test_backoff_ends_and_database_is_read_again(self, tmp_path, monkeypatch) -> None:
        project = self._project(tmp_path, monkeypatch)
        real_create_engine = create_engine
        clock = [1000.0]
        monkeypatch.setattr(loader.time, "monotonic", lambda: clock[0])

        def locked(*args, **kwargs):
            raise RuntimeError("database is locked")

        monkeypatch.setattr("sqlalchemy.create_engine", locked)
        assert load_config(project).base_branch == "main"
        monkeypatch.setattr("sqlalchemy.create_engine", real_create_engine)
        assert load_config(project).base_branch == "main"  # still inside the window
        clock[0] += db_loader.DB_FAILURE_BACKOFF_S + 1
        assert load_config(project).base_branch == "one"

    def test_backoff_window_grows_with_consecutive_failures_and_is_capped(self) -> None:
        windows = [db_loader.db_failure_backoff(n) for n in range(1, 8)]
        assert windows[0] == db_loader.DB_FAILURE_BACKOFF_S
        assert windows[1] == 2 * windows[0]
        assert windows == sorted(windows)
        assert max(windows) == db_loader.DB_FAILURE_BACKOFF_MAX_S
        assert db_loader.DB_FAILURE_BACKOFF_S > db_loader.PG_CONNECT_TIMEOUT_S

    def test_remote_database_entry_expires(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql+asyncpg://u:pw@127.0.0.1:1/db")
        _, ttl = config_fingerprint(tmp_path.resolve())
        assert ttl == db_loader.PG_CONFIG_CACHE_TTL_S

    def test_auto_migration_on_postgres_warns_instead_of_silently_returning(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql+asyncpg://u:pw@127.0.0.1:1/db")
        monkeypatch.setattr(db_loader, "_warned_once", set())
        errors: list[str] = []
        monkeypatch.setattr(db_loader.log, "error", lambda message, **kw: errors.append(message))
        db_loader._save_config_to_db_sync(tmp_path, {"github_repo": "a/b"}, only_if_empty=True)
        assert len(errors) == 1
        assert "SQLite" in errors[0]
        assert SECRET not in errors[0]


def _engine_builders_in_async_defs(tree: ast.AST) -> list[tuple[int, str]]:
    """(line, callee) for each synchronous ``create_engine`` call directly inside an ``async def``.

    ``create_async_engine`` is not flagged: it is lazy and built once per URL by ``sova.db.session``.
    A nested synchronous ``def`` is skipped: it is the shape handed to ``asyncio.to_thread``.
    """
    found: list[tuple[int, str]] = []

    def visit(node: ast.AST, in_async: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.AsyncFunctionDef):
                visit(child, True)
            elif isinstance(child, (ast.FunctionDef, ast.Lambda)):
                visit(child, False)
            else:
                if in_async and isinstance(child, ast.Call):
                    func = child.func
                    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                    if name == "create_engine":
                        found.append((child.lineno, name))
                visit(child, in_async)

    visit(tree, False)
    return found


class TestNoEngineBuiltInAsyncDef:
    def test_guard_detects_an_engine_built_in_async_def(self) -> None:
        tree = ast.parse("async def handler():\n    engine = create_engine('sqlite://')\n")
        assert _engine_builders_in_async_defs(tree) == [(2, "create_engine")]

    def test_guard_allows_a_sync_helper_nested_in_async_def(self) -> None:
        source = "async def handler():\n    def build():\n        return sa.create_engine('sqlite://')\n"
        assert _engine_builders_in_async_defs(ast.parse(source)) == []

    def test_no_request_path_builds_an_engine_in_async_def(self) -> None:
        offenders = []
        for path in sorted((REPO_ROOT / "sova").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            offenders += [
                f"{path.relative_to(REPO_ROOT)}:{line} {name}" for line, name in _engine_builders_in_async_defs(tree)
            ]
        assert offenders == [], (
            "An engine built inside an async def blocks the event loop on every call; "
            "read config through load_config() (cached) or build the engine in a sync helper:\n" + "\n".join(offenders)
        )
