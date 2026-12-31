"""The one-time import of a project's old ``sova.toml`` into its settings database (``sova.config.legacy_toml``)."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import os
import sqlite3
import threading
import traceback
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import typer
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import OperationalError
from structlog.testing import capture_logs
from typer.testing import CliRunner

from sova.adapters.starter_milestones import create_starter_milestones
from sova.cli.app import app as cli_app
from sova.cli.commands.project import _install, _setup
from sova.config import db_loader, legacy_toml
from sova.config import registry as registry_mod
from sova.config.db_loader import insert_missing_settings, save_setup_config
from sova.config.legacy_toml import (
    ARCHIVE_PATH,
    IMPORT_MARKER_KEY,
    ImportStatus,
    LegacyConfigError,
    import_legacy_config,
)
from sova.config.loader import invalidate_config_cache, load_config
from sova.config.models import ProjectConfig
from sova.config.root import is_project_dir, resolve_config_root
from sova.dashboard.app import create_app
from sova.db.session import get_session, init_db
from sova.git.artifact_exclusions import RUNTIME_STATE_PATHS
from sova.settings import store
from sova.settings.model_profile import apply_model_profile
from sova.settings.store import get_grouped_settings, reset_config, update_config
from sova.utils.diagnostics import _check_sova_config
from tests.conftest import csrf_request_headers, seed_project_settings
from tests.process_fakes import git, init_git_project

SOVA_ROOT = Path(legacy_toml.__file__).parents[1]
FILE = legacy_toml.LEGACY_CONFIG_FILE

pytestmark = pytest.mark.usefixtures("_dispose_project_engines", "migrated_db_from_template")


@pytest.fixture(autouse=True)
def _own_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
    resolve_config_root.cache_clear()
    yield
    resolve_config_root.cache_clear()


def _write(project: Path, text: str) -> Path:
    path = project / FILE
    path.write_text(text, encoding="utf-8")
    return path


def _rows(project: Path) -> dict[str, str]:
    """Every stored row as its raw text, the import marker included."""
    with closing(sqlite3.connect(project / ".claude" / "sova.db")) as conn:
        return dict(conn.execute("SELECT key, value FROM project_settings"))


def _doctor(project: Path) -> dict[str, tuple[bool, str]]:
    return {check.name: (check.passed, check.detail) for check in _check_sova_config(project)}


def _blocking(project: Path) -> list[str]:
    """The failed checks that make `sova doctor` fail, rather than warn."""
    return [check.name for check in _check_sova_config(project) if check.required and not check.passed]


class TestImportedValues:
    @pytest.mark.parametrize(
        ("text", "stored", "expected", "inserted"),
        [
            pytest.param(
                'base_branch = "develop"\n',
                {"github_repo": "o/r"},
                {"base_branch": "develop", "github_repo": "o/r"},
                {"base_branch"},
                id="only-in-the-file",
            ),
            pytest.param(
                'base_branch = "develop"\n[agent]\nmax_budget = 7\n',
                {"base_branch": "trunk", "agent.max_budget": 9},
                {"base_branch": "trunk", "agent": {"max_budget": 9}},
                set(),
                id="database-wins",
            ),
            pytest.param(
                '[llm.routing]\ndevelop = "file"\nreview = "file"\n',
                {"llm.routing.develop": "db"},
                {"llm": {"routing": {"develop": "db", "review": "file"}}},
                {"llm.routing.review"},
                id="mapping-in-both-as-rows",
            ),
            pytest.param(
                '[llm.routing]\ndevelop = "file"\nreview = "file"\n',
                {"llm.routing": {"develop": "db"}},
                {"llm": {"routing": {"develop": "db", "review": "file"}}},
                {"llm.routing.review"},
                id="mapping-in-both-as-one-row",
            ),
            pytest.param(
                '[llm.model_aliases]\n"v1.5" = "file"\nplain = "file"\n',
                {"llm.model_aliases.plain": "db"},
                {"llm": {"model_aliases": {"v1.5": "file", "plain": "db"}}},
                {"llm.model_aliases"},
                id="mapping-key-with-a-dot",
            ),
            pytest.param(
                "[ldap.attribute_map]\n",
                {},
                {"ldap": {"attribute_map": {}}},
                {"ldap.attribute_map"},
                id="emptied-mapping",
            ),
            pytest.param(
                '[project]\ngithub_repo = "o/r"\nnot_a_setting = 1\n[agent]\n',
                {},
                {"github_repo": "o/r"},
                {"github_repo"},
                id="project-table",
            ),
            pytest.param(
                "[commit]\nno_ai_coauthor = true\n"
                "[fleet]\ntelemetry_window_days = 3\ncache_ttl_seconds = 60\n"
                '[telemetry]\nhub_url = "https://hub.example.com"\n',
                {},
                {"commit": {"ai_coauthor": False}, "fleet": {"cache_ttl_seconds": 60}},
                {"commit.ai_coauthor", "fleet.cache_ttl_seconds"},
                id="deprecated-keys",
            ),
            pytest.param(
                "[commit]\nno_ai_coauthor = true\n",
                {"commit.ai_coauthor": True},
                {"commit": {"ai_coauthor": True}},
                set(),
                id="database-has-the-current-name-of-a-deprecated-key",
            ),
            pytest.param("", {"github_repo": "o/r"}, {"github_repo": "o/r"}, set(), id="empty-file"),
        ],
    )
    def test_the_config_is_the_merge_and_no_stored_row_changes(
        self, tmp_path: Path, text: str, stored: dict[str, Any], expected: dict[str, Any], inserted: set[str]
    ) -> None:
        seed_project_settings(tmp_path)
        with closing(sqlite3.connect(tmp_path / ".claude" / "sova.db")) as conn, conn:
            conn.executemany(
                "INSERT INTO project_settings (key, value) VALUES (?, ?)",
                [(key, json.dumps(value)) for key, value in stored.items()],
            )
        before = _rows(tmp_path)
        _write(tmp_path, text)

        cfg = load_config(tmp_path)

        after = _rows(tmp_path)
        assert {key: after[key] for key in before} == before
        assert after.keys() - before.keys() == inserted | {IMPORT_MARKER_KEY}
        unset = {"commit": {"types": cfg.commit.types, "scopes": cfg.commit.scopes, **expected.get("commit", {})}}
        assert cfg == ProjectConfig(**{**expected, **unset})
        assert not (tmp_path / FILE).exists()
        assert (tmp_path / ARCHIVE_PATH).read_text(encoding="utf-8") == text
        invalidate_config_cache(tmp_path)
        assert load_config(tmp_path) == cfg

    def test_the_file_value_is_stored_while_the_environment_overrides_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seed_project_settings(tmp_path)
        _write(tmp_path, '[agent]\nmodel = "from-file"\n')
        monkeypatch.setenv("SOVA_AGENT_MODEL", "from-env")

        assert load_config(tmp_path).agent.model == "from-env"
        monkeypatch.delenv("SOVA_AGENT_MODEL")
        assert load_config(tmp_path).agent.model == "from-file"

    def test_an_out_of_range_number_is_imported_and_loads_as_its_default(self, tmp_path: Path) -> None:
        seed_project_settings(tmp_path)
        _write(tmp_path, "[ci]\nmax_fix_attempts = 99\n")

        assert load_config(tmp_path).ci.max_fix_attempts == ProjectConfig().ci.max_fix_attempts
        assert _rows(tmp_path)["ci.max_fix_attempts"] == "99"

    def test_without_a_database_the_file_is_read_and_left_for_the_import_after_init_db(self, tmp_path: Path) -> None:
        _write(tmp_path, 'github_repo = "o/r"\n[agent]\nmax_budget = 7\n')

        before = load_config(tmp_path)
        assert (before.github_repo, before.agent.max_budget) == ("o/r", 7)
        assert _doctor(tmp_path)["config"] == (True, f"{FILE}, imported once the project has a database")
        assert (tmp_path / FILE).exists()
        assert not (tmp_path / ".claude").exists()

        asyncio.run(init_db(tmp_path))
        assert import_legacy_config(tmp_path).status is ImportStatus.IMPORTED
        assert load_config(tmp_path) == before
        assert (tmp_path / ARCHIVE_PATH).exists()

    def test_a_database_outside_a_project_without_a_claude_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'shared.db'}")
        asyncio.run(init_db(project))
        _write(project, 'base_branch = "develop"\n')
        assert not (project / ".claude").exists()

        assert load_config(project).base_branch == "develop"
        assert (project / ARCHIVE_PATH).exists()
        assert not (project / FILE).exists()


class TestRunsOnce:
    @pytest.mark.parametrize("tracked", [False, True])
    async def test_a_setting_reset_after_the_import_stays_reset(self, tmp_path: Path, tracked: bool) -> None:
        init_git_project(tmp_path)
        seed_project_settings(tmp_path)
        _write(tmp_path, "max_parallel_agents = 7\n")
        if tracked:
            git(tmp_path, "add", FILE)
        with capture_logs() as logs:
            assert load_config(tmp_path).max_parallel_agents == 7

        assert "error" not in await reset_config(tmp_path, key="max_parallel_agents")

        invalidate_config_cache(tmp_path)
        assert load_config(tmp_path).max_parallel_agents == ProjectConfig().max_parallel_agents
        assert (tmp_path / FILE).exists() is tracked
        left = [entry for entry in logs if entry["event"] == "legacy_config.no_longer_read"]
        assert [(entry["path"], entry["reason"]) for entry in left] == (
            [(str(tmp_path / FILE), "it is tracked by git")] if tracked else []
        )
        row = _doctor(tmp_path).get(f"old {FILE}")
        assert row == ((False, "no longer read, can be deleted (it is tracked by git)") if tracked else None)
        assert _blocking(tmp_path) == [], "a file to clean up stops nothing"

    def test_a_file_created_after_the_import_is_neither_imported_nor_moved(self, tmp_path: Path) -> None:
        seed_project_settings(tmp_path)
        _write(tmp_path, 'github_repo = "o/r"\n')
        load_config(tmp_path)
        (tmp_path / ARCHIVE_PATH).unlink()
        _write(tmp_path, 'github_repo = "other/repo"\nbase_branch = "x"\n')
        invalidate_config_cache(tmp_path)

        with capture_logs() as logs:
            cfg = load_config(tmp_path)
            invalidate_config_cache(tmp_path)
            load_config(tmp_path)

        assert (cfg.github_repo, cfg.base_branch) == ("o/r", "main")
        assert (tmp_path / FILE).exists()
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["legacy_config.no_longer_read"]

    @pytest.mark.parametrize("in_place", [True, False], ids=["file-in-place", "only-the-archive"])
    def test_a_recreated_database_gets_a_file_still_in_place_and_never_the_archive(
        self, tmp_path: Path, in_place: bool
    ) -> None:
        seed_project_settings(tmp_path)
        _write(tmp_path, 'github_repo = "o/r"\n')
        load_config(tmp_path)
        if in_place:
            (tmp_path / ARCHIVE_PATH).rename(tmp_path / FILE)
        (tmp_path / ".claude" / "sova.db").unlink()
        seed_project_settings(tmp_path)

        assert load_config(tmp_path).github_repo == ("o/r" if in_place else "")

    @pytest.mark.parametrize("raced", [False, True])
    def test_a_database_another_project_was_imported_into_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raced: bool
    ) -> None:
        first, second = tmp_path / "first", tmp_path / "second"
        first.mkdir()
        second.mkdir()
        monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path / 'shared.db'}")
        asyncio.run(init_db(first))
        _write(first, 'github_repo = "o/first"\n')
        git(tmp_path, "init", str(first))
        git(first, "add", FILE)
        _write(second, 'github_repo = "o/second"\ntest_cmd = "make second"\n')
        assert load_config(first).github_repo == "o/first"

        real_read = db_loader.stored_row_text
        answers = iter([(True, None)] if raced else [])
        with patch.object(db_loader, "stored_row_text", lambda *args: next(answers, None) or real_read(*args)):
            with pytest.raises(LegacyConfigError, match="each project needs its own database") as caught:
                load_config(second)

        assert str(second / FILE) in str(caught.value)
        assert str(first) in str(caught.value)
        assert caught.value.unavailable is False
        assert _doctor(second) == {"config": (False, str(caught.value))}
        assert (second / FILE).exists()
        # A project that was moved finds its own marker under the old path.
        moved = first.rename(tmp_path / "moved")
        assert load_config(moved).github_repo == "o/first"

    async def test_the_marker_is_no_setting(self, tmp_path: Path) -> None:
        seed_project_settings(tmp_path)
        _write(tmp_path, "")
        load_config(tmp_path)
        assert IMPORT_MARKER_KEY in _rows(tmp_path)

        assert get_grouped_settings(tmp_path)["leftover"] == []
        assert (await reset_config(tmp_path, key=IMPORT_MARKER_KEY)).get("unknown") is True
        assert IMPORT_MARKER_KEY in _rows(tmp_path)

    def test_only_one_of_two_racing_imports_writes(self, tmp_path: Path) -> None:
        seed_project_settings(tmp_path)
        start = threading.Barrier(2)
        won: dict[str, bool] = {}

        def run(name: str) -> None:
            start.wait()
            won[name] = insert_missing_settings(
                tmp_path, IMPORT_MARKER_KEY, str(tmp_path), lambda _stored: {"base_branch": name}
            )

        threads = [threading.Thread(target=run, args=(name,)) for name in ("one", "two")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        assert sorted(won.values()) == [False, True]
        winner = next(name for name, result in won.items() if result)
        assert json.loads(_rows(tmp_path)["base_branch"]) == winner

    @pytest.mark.parametrize(
        ("step", "answer"), [("stored_row_text", (True, None)), ("insert_missing_settings", False)]
    )
    def test_a_file_another_process_moves_meanwhile_is_a_finished_import(
        self, tmp_path: Path, step: str, answer: object
    ) -> None:
        """The other process commits and moves the file after this one looked for it, before the *step* returns."""
        seed_project_settings(tmp_path)
        path = _write(tmp_path, 'github_repo = "o/r"\n')
        real_insert = db_loader.insert_missing_settings

        def other_process() -> None:
            real_insert(tmp_path, IMPORT_MARKER_KEY, str(tmp_path), lambda _stored: {"github_repo": "o/r"})
            path.rename(tmp_path / ARCHIVE_PATH)

        def raced(*args: Any) -> object:
            other_process()
            return answer

        with patch.object(db_loader, step, raced):
            assert load_config(tmp_path).github_repo == "o/r"


class TestFailedImport:
    @staticmethod
    def _assert_refused(project: Path, before: dict[str, str], *named: str) -> LegacyConfigError:
        with capture_logs() as logs, pytest.raises(LegacyConfigError) as caught:
            load_config(project)
        for text in (str(project / FILE), *named):
            assert text in str(caught.value)
        errors = [entry for entry in logs if entry["log_level"] == "error"]
        assert [(entry["event"], entry["path"]) for entry in errors] == [
            ("legacy_config.import_failed", str(project / FILE))
        ]
        assert "s3cret" not in repr(logs)
        assert _rows(project) == before
        assert os.path.lexists(project / FILE)
        assert not (project / ARCHIVE_PATH).exists()
        return caught.value

    @pytest.mark.parametrize(
        ("content", "named"),
        [
            pytest.param(b'token = "s3cret"\nbroken = = 1\n', ["TOMLDecodeError at line 2, column 10"], id="malformed"),
            pytest.param(b'token = "s3cret \xff"\n', ["UnicodeDecodeError"], id="not-utf-8"),
            pytest.param(None, ["IsADirectoryError"], id="unreadable"),
            pytest.param(b'project = "s3cret"\n', ["'project' is not a table"], id="project-is-no-table"),
            pytest.param(b'[task_source]\ntype = "s3cret"\n', ["task_source.type (literal_error)"], id="invalid"),
            pytest.param(
                b'[llm.model_aliases]\n"v1.5" = "s3cret"\n', ["in the way of: llm.model_aliases"], id="no-row-for-it"
            ),
        ],
    )
    def test_nothing_is_stored_and_no_config_loads(
        self, tmp_path: Path, content: bytes | None, named: list[str]
    ) -> None:
        seed_project_settings(tmp_path, {"github_repo": "o/r"})
        with closing(sqlite3.connect(tmp_path / ".claude" / "sova.db")) as conn, conn:
            conn.execute("INSERT INTO project_settings (key, value) VALUES ('llm.model_aliases', '{\"a\": \"b\"}')")
        if content is None:
            (tmp_path / FILE).mkdir()
        else:
            (tmp_path / FILE).write_bytes(content)

        error = self._assert_refused(tmp_path, _rows(tmp_path), *named)

        assert error.unavailable is False
        assert "s3cret" not in "".join(traceback.format_exception(error))
        frames = [frame for frame, _line in traceback.walk_tb(error.__traceback__)]
        in_import = [frame.f_code.co_name for frame in frames if frame.f_globals is vars(legacy_toml)]
        assert in_import == ["import_legacy_config"], "a renderer that prints locals would show the parsed file"
        assert _doctor(tmp_path) == {"config": (False, str(error))}
        assert _blocking(tmp_path) == ["config"]

    def test_a_stored_row_that_is_not_json_is_not_taken_for_a_value(self, tmp_path: Path) -> None:
        seed_project_settings(tmp_path)
        with closing(sqlite3.connect(tmp_path / ".claude" / "sova.db")) as conn, conn:
            conn.execute("INSERT INTO project_settings (key, value) VALUES ('base_branch', 'not json')")
        _write(tmp_path, 'base_branch = "develop"\n')

        self._assert_refused(tmp_path, _rows(tmp_path), "in the way of: base_branch")

    def test_a_dangling_link_is_not_an_absent_file(self, tmp_path: Path) -> None:
        seed_project_settings(tmp_path)
        (tmp_path / FILE).symlink_to(tmp_path / "gone")

        self._assert_refused(tmp_path, _rows(tmp_path), "a link to a file that does not exist")

    @pytest.mark.parametrize(
        ("refuse", "allow", "kind"),
        [
            pytest.param("BEGIN IMMEDIATE", "ROLLBACK", "OperationalError", id="locked"),
            *(
                pytest.param(
                    f"CREATE TRIGGER refuse BEFORE INSERT ON project_settings WHEN NEW.key = '{key}' "
                    "BEGIN SELECT RAISE(ABORT, 's3cret'); END",
                    "DROP TRIGGER refuse",
                    "IntegrityError",
                    id=f"insert-of-{name}-fails",
                )
                for name, key in (("the-last-value", "test_cmd"), ("the-marker", IMPORT_MARKER_KEY))
            ),
        ],
    )
    def test_a_database_that_refuses_the_write_keeps_none_of_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refuse: str, allow: str, kind: str
    ) -> None:
        """The values and the marker are one transaction: half of it would be taken for a finished import."""
        seed_project_settings(tmp_path, {"github_repo": "o/r"})
        before = _rows(tmp_path)
        _write(tmp_path, 'base_branch = "develop"\ntest_cmd = "make it"\n')
        monkeypatch.setattr(db_loader, "_engine_kwargs", lambda _url: {"connect_args": {"timeout": 0}})
        with closing(sqlite3.connect(tmp_path / ".claude" / "sova.db", isolation_level=None)) as other:
            other.execute(refuse)
            error = self._assert_refused(tmp_path, before, f"cannot be written ({kind})")
            other.execute(allow)

        assert error.unavailable is True
        cfg = load_config(tmp_path)
        assert (cfg.base_branch, cfg.test_cmd) == ("develop", "make it")

    @pytest.fixture
    def _fresh_psycopg_probe(self) -> Iterator[None]:
        db_loader._psycopg_available.cache_clear()
        yield
        db_loader._psycopg_available.cache_clear()

    @pytest.mark.usefixtures("_fresh_psycopg_probe")
    @pytest.mark.parametrize("driver", [True, False], ids=["unreachable", "no-driver"])
    def test_a_remote_database_that_cannot_be_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, driver: bool
    ) -> None:
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object() if driver else None)
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://u:s3cret@127.0.0.1:1/db")
        monkeypatch.setattr("sqlalchemy.create_engine", _raise_operational_error)
        _write(tmp_path, 'base_branch = "develop"\n')

        with capture_logs() as logs, pytest.raises(LegacyConfigError) as caught:
            load_config(tmp_path)

        assert "legacy_config.import_failed" in [entry["event"] for entry in logs]
        assert "s3cret" not in repr(logs)
        assert caught.value.unavailable is True
        assert ("OperationalError" if driver else "psycopg") in str(caught.value)
        assert "s3cret" not in "".join(traceback.format_exception(caught.value))
        assert (tmp_path / FILE).exists()

    def test_an_outage_after_the_import_serves_the_last_good_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A tracked file stays in place, which must not turn every later database outage into an import failure."""
        init_git_project(tmp_path)
        seed_project_settings(tmp_path)
        _write(tmp_path, 'base_branch = "develop"\n')
        git(tmp_path, "add", FILE)
        load_config(tmp_path)
        assert load_config(tmp_path).base_branch == "develop"
        db_loader.touch_settings_stamp(tmp_path)
        monkeypatch.setattr("sqlalchemy.create_engine", _raise_operational_error)

        assert load_config(tmp_path).base_branch == "develop"

    async def test_a_caller_that_handles_a_malformed_config_handles_this_failure(self, tmp_path: Path) -> None:
        seed_project_settings(tmp_path)
        _write(tmp_path, "broken = = 1\n")

        result = await create_starter_milestones(tmp_path)

        assert result["status"] == "error"
        assert FILE in result["detail"]

    async def test_a_value_cannot_be_removed_while_the_file_would_set_it_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mapping = "task_source.jira_priority_mapping"
        rows = {"max_parallel_agents": 7, "llm.routing.develop": "m", f"{mapping}.P1": "high"}
        seed_project_settings(tmp_path, rows)
        _write(tmp_path, "broken = = 1\n")
        before = _rows(tmp_path)

        for result in (
            await reset_config(tmp_path, key="max_parallel_agents"),
            await reset_config(tmp_path, key="llm.routing.develop"),
            await update_config(tmp_path, key="llm.routing", value="{}"),
            await update_config(tmp_path, key=mapping, value="{}"),
        ):
            assert "unavailable" not in result, "no retry repairs a broken file"
            assert FILE in result["error"]
        assert _rows(tmp_path) == before
        # A single value is how a bad one in the file gets repaired, so it still saves.
        assert (await update_config(tmp_path, key="base_branch", value="develop"))["status"] == "ok"

        _write(tmp_path, "")
        monkeypatch.setattr("sqlalchemy.create_engine", _raise_operational_error)
        assert (await reset_config(tmp_path, key="max_parallel_agents"))["unavailable"] is True

    async def test_a_value_removed_before_the_database_exists_stays_removed(self, tmp_path: Path) -> None:
        _write(tmp_path, '[llm.routing]\ndevelop = "m"\n')

        assert (await update_config(tmp_path, key="llm.routing", value="{}"))["status"] == "ok"

        assert load_config(tmp_path).llm.routing == {}

    async def test_a_value_removed_through_a_worktree_imports_into_the_main_checkout(self, tmp_path: Path) -> None:
        main, worktree = tmp_path / "main", tmp_path / "wt"
        main.mkdir()
        init_git_project(main)
        git(main, "worktree", "add", str(worktree))
        _write(main, "max_parallel_agents = 7\n")

        assert await store._pending_import_error(worktree) is None
        assert "max_parallel_agents" in _rows(main)
        assert not (worktree / ".claude").exists()

        _write(main, "max_parallel_agents = 7\n")
        (main / ".claude" / "sova.db").unlink()
        with patch("sova.db.session.init_db_for_project", AsyncMock()):
            assert (await store._pending_import_error(worktree) or {}).get("unavailable") is True


def _raise_operational_error(*_args: Any, **_kwargs: Any) -> None:
    raise OperationalError("SELECT 1", {"value": "s3cret"}, Exception("s3cret"))


class TestFailedMove:
    @pytest.mark.parametrize("cause", ["archive-exists", "git-fails", "git-missing", "not-writable"])
    def test_the_import_stands_and_the_file_is_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cause: str
    ) -> None:
        seed_project_settings(tmp_path)
        _write(tmp_path, 'github_repo = "o/r"\n')
        archive = tmp_path / ARCHIVE_PATH
        reason = {
            "archive-exists": f"{ARCHIVE_PATH} already exists",
            "git-fails": "git could not say whether it is tracked",
            "git-missing": "git could not say whether it is tracked",
            "not-writable": f"it could not be moved to {ARCHIVE_PATH} (PermissionError)",
        }[cause]
        if cause == "archive-exists":
            archive.write_text("older", encoding="utf-8")
        elif cause == "git-fails":
            (tmp_path / ".git").mkdir()
        elif cause == "git-missing":
            init_git_project(tmp_path)
            monkeypatch.setenv("PATH", str(tmp_path / "nowhere"))
        else:
            monkeypatch.setattr(Path, "rename", _raise_permission_error)

        with capture_logs() as logs:
            assert load_config(tmp_path).github_repo == "o/r"

        warnings = [e for e in logs if e["log_level"] == "warning" and e["event"].startswith("legacy_config.")]
        assert [(e["path"], e["reason"]) for e in warnings] == [(str(tmp_path / FILE), reason)]
        assert (tmp_path / FILE).read_text(encoding="utf-8") == 'github_repo = "o/r"\n'
        assert (archive.read_text(encoding="utf-8") if archive.exists() else None) == (
            "older" if cause == "archive-exists" else None
        )
        assert _doctor(tmp_path)[f"old {FILE}"] == (False, f"no longer read, can be deleted ({reason})")


def _raise_permission_error(*_args: Any) -> None:
    raise PermissionError("read-only")


def test_no_value_is_logged(tmp_path: Path) -> None:
    seed_project_settings(tmp_path)
    _write(tmp_path, '[task_source]\njira_api_token = "s3cret-token"\n[llm]\napi_base = "https://s3cret.example"\n')

    with capture_logs() as logs:
        load_config(tmp_path)

    assert "legacy_config.imported" in [entry["event"] for entry in logs]
    assert "s3cret" not in repr(logs)


@pytest.mark.parametrize("subdir", ["", "pkg[1]"], ids=["repository-root", "subdirectory"])
def test_the_archive_is_kept_out_of_commits_and_stashes(tmp_path: Path, subdir: str) -> None:
    assert ARCHIVE_PATH in RUNTIME_STATE_PATHS
    init_git_project(tmp_path)
    project = tmp_path / subdir
    project.mkdir(exist_ok=True)
    (project / ".gitignore").write_text(f"{FILE}\nsova.db*\n", encoding="utf-8")
    seed_project_settings(project)
    _write(project, '[task_source]\njira_api_token = "s3cret-token"\n')

    load_config(project)

    assert (project / ARCHIVE_PATH).exists()
    assert "sova.toml.old" not in git(tmp_path, "status", "--porcelain", "--untracked-files=all")


class TestProjectLookup:
    def test_a_linked_worktree_uses_the_main_checkouts_file(self, tmp_path: Path) -> None:
        main, worktree = tmp_path / "main", tmp_path / "wt"
        main.mkdir()
        init_git_project(main)
        _write(main, 'github_repo = "main/repo"\n')
        git(main, "add", FILE)
        git(main, "commit", "-m", "config")
        git(main, "worktree", "add", str(worktree))
        _write(worktree, 'github_repo = "worktree/repo"\n')

        assert load_config(worktree).github_repo == "main/repo"
        seed_project_settings(main)
        assert load_config(worktree).github_repo == "main/repo"
        assert "github_repo" in _rows(main)
        assert (worktree / FILE).exists()
        assert not (worktree / ".claude").exists()

    def test_a_subtree_project_in_a_linked_worktree_uses_the_main_checkouts_subtree(self, tmp_path: Path) -> None:
        main, worktree = tmp_path / "main", tmp_path / "wt"
        project, copy = main / "apps" / "web", worktree / "apps" / "web"
        project.mkdir(parents=True)
        init_git_project(main)
        _write(project, "max_parallel_agents = 7\n")
        git(main, "add", ".")
        git(main, "commit", "-m", "config")
        git(main, "worktree", "add", str(worktree))
        assert (copy / FILE).exists()

        assert resolve_config_root(copy) == project
        seed_project_settings(project)
        assert load_config(copy).max_parallel_agents == 7
        seed_project_settings(project, {"max_parallel_agents": 5})
        assert load_config(copy).max_parallel_agents == 5, "the worktree's copy of the file was read again"
        assert not (copy / ".claude").exists()
        # A directory no project lives in answers as it does in the main checkout.
        assert resolve_config_root(worktree / "apps") == resolve_config_root(main / "apps") == main

    def test_a_submodule_with_a_file_is_its_own_project(self, tmp_path: Path) -> None:
        init_git_project(tmp_path)
        submodule = tmp_path / "sub"
        (tmp_path / ".git" / "modules").mkdir()
        git(tmp_path, "init", "--separate-git-dir", str(tmp_path / ".git" / "modules" / "sub"), str(submodule))
        assert (submodule / ".git").is_file()
        _write(submodule, 'github_repo = "sub/repo"\n')

        assert resolve_config_root(submodule) == submodule
        assert load_config(submodule).github_repo == "sub/repo"

    def test_a_registered_project_without_a_database_file_is_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PostgreSQL: nothing in a subtree project's own directory says it is one, and git answers the whole repo."""
        init_git_project(tmp_path)
        project = tmp_path / "apps" / "web"
        project.mkdir(parents=True)
        assert not is_project_dir(project)
        assert resolve_config_root(project) == tmp_path
        resolve_config_root.cache_clear()
        monkeypatch.setenv("SOVA_DATABASE_URL", "postgresql://db.example/sova")
        registry_mod.register_project(project)

        assert is_project_dir(project)
        assert resolve_config_root(project) == project


class TestEntryPoints:
    @pytest.mark.parametrize("update", [False, True])
    async def test_install_keeps_the_files_values(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, update: bool
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        init_git_project(project)
        _write(project, 'base_branch = "develop"\n[agent]\nmodel = "claude-opus-5-5"\n')
        profile = {"agent.model": "claude-haiku-5-5", "roles.reviewer_model": "claude-sonnet-5-5"}
        monkeypatch.setattr("sova.settings.model_profile.load_model_profile", lambda: (profile, None))

        await _install(path=project, no_dashboard=True, update=update)
        await apply_model_profile(project)

        cfg = load_config(project)
        assert (cfg.base_branch, cfg.agent.model) == ("develop", "claude-opus-5-5")
        assert cfg.roles.reviewer_model == "claude-sonnet-5-5"
        assert (project / ARCHIVE_PATH).exists()

    async def test_install_stores_no_default_when_the_database_cannot_be_opened(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        init_git_project(tmp_path)
        seed_project_settings(tmp_path)
        _write(tmp_path, 'base_branch = "develop"\n')
        locked_once = AsyncMock(side_effect=[OperationalError("s", {}, Exception("locked")), None, None])

        with patch("sova.db.session.init_db", locked_once), pytest.raises(typer.Exit) as exited:
            await _install(path=tmp_path, no_dashboard=True, update=False)

        assert exited.value.exit_code == 1
        assert FILE in capsys.readouterr().err.replace("\n", "")
        assert _rows(tmp_path) == {}
        assert (tmp_path / FILE).exists()

    @pytest.mark.parametrize("entry", ["cli", "page"])
    async def test_a_setup_wizard_that_cannot_read_the_database_changes_nothing(
        self, tmp_path: Path, setup_root_tmp: Path, entry: str
    ) -> None:
        init_git_project(tmp_path)
        seed_project_settings(tmp_path)
        _write(tmp_path, "[agent]\nstep_timeout = 900\n")
        load_config(tmp_path)
        before = _rows(tmp_path)

        with patch("sqlalchemy.ext.asyncio.AsyncSession.execute", AsyncMock(side_effect=_raise_operational_error)):
            if entry == "cli":
                with pytest.raises(typer.Exit):
                    await _setup(path=tmp_path)
            else:
                app = create_app(project_dir=tmp_path)
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    client.headers.update(csrf_request_headers(client))
                    with patch("sqlalchemy.create_engine", _raise_operational_error):
                        scan = await client.post("/api/setup/scan", json={"project_path": str(tmp_path)})
                    saved = await client.post("/api/setup/configure", json={"project_path": str(tmp_path)})
                # "Not installed" would offer the detected defaults as the form to save.
                assert (scan.status_code, scan.json()) == (503, {"detail": "The settings database could not be read"})
                assert saved.status_code == 503, saved.text
                assert "s3cret" not in saved.text

        assert _rows(tmp_path) == before

    @pytest.mark.parametrize("imported_before", [False, True])
    async def test_the_setup_wizards_keep_what_the_file_set(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        setup_root_tmp: Path,
        capsys: pytest.CaptureFixture[str],
        imported_before: bool,
    ) -> None:
        """Both save whole sections, which would delete the other rows of a section, whoever imported them."""
        text = (
            'base_branch = "develop"\n[agent]\nmax_budget = 7\nstep_timeout = 900\n'
            '[task_source.jira_status_mapping]\n"Q.A." = "in_review"\nOld = "backlog"\n'
        )
        by_cli, by_page = tmp_path / "cli", tmp_path / "page"
        for project in (by_cli, by_page):
            init_git_project(project)
            _write(project, text)
            if imported_before:
                seed_project_settings(project)
                load_config(project)

        monkeypatch.setattr("sova.cli.commands.project._offer_starter_milestones", AsyncMock())
        await _setup(path=by_cli)
        output = " ".join(capsys.readouterr().err.split())
        assert "Configuration saved to database." in output
        assert "Kept stored values for: base_branch, agent.max_budget (change with sova config set)" in output
        assert "develop" not in output, "a stored value can be a secret"
        with patch("sova.cli.commands.project._install", AsyncMock()):
            await _setup(path=by_cli)
        output = " ".join(capsys.readouterr().err.split())
        assert "The stored configuration was not changed." in output
        assert "Configuration saved" not in output
        app = create_app(project_dir=tmp_path)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(csrf_request_headers(client))
            scan = await client.post("/api/setup/scan", json={"project_path": str(by_page)})
            mapping = {"To Do": "backlog"}
            form = {"project_path": str(by_page), "base_branch": "form", "task_source": "jira"}
            form["jira_status_mapping"] = mapping
            saved = await client.post("/api/setup/configure", json=form)

        assert scan.json().get("already_installed") is True, scan.text
        assert scan.json()["existing_config"]["base_branch"] == "develop"
        assert saved.status_code == 200, saved.text
        # The command line only detects defaults, so the file wins; what the operator submits in the form wins over it.
        cli, page = load_config(by_cli), load_config(by_page)
        assert (cli.base_branch, cli.agent.max_budget, cli.agent.step_timeout) == ("develop", 7, 900)
        assert (page.base_branch, page.agent.step_timeout) == ("form", 900)
        # A key with a dot survives the command line's save, and the form's mapping replaces the stored one.
        assert cli.task_source.jira_status_mapping == {"Q.A.": "in_review", "Old": "backlog"}
        assert page.task_source.jira_status_mapping == mapping

    async def test_the_setup_form_replaces_a_mapping_but_not_a_nested_section(self, tmp_path: Path) -> None:
        rows = {"mcp.atlassian.token": "t", "mcp.atlassian.enabled": False, "llm.routing.develop": "old"}
        seed_project_settings(tmp_path, {**rows, IMPORT_MARKER_KEY: str(tmp_path)})
        form = {"mcp": {"atlassian": {"enabled": True}}, "llm": {"routing": {"review": "new"}}}

        async with await get_session(project_dir=tmp_path) as session, session.begin():
            await save_setup_config(session, form, stored_wins=False)

        stored = {key: json.loads(value) for key, value in _rows(tmp_path).items() if key != IMPORT_MARKER_KEY}
        assert stored == {"mcp.atlassian.token": "t", "mcp.atlassian.enabled": True, "llm.routing.review": "new"}

    @pytest.mark.parametrize("text", ['github_repo = "o/r"\n', "broken = = 1\n"], ids=["imported", "malformed"])
    async def test_a_scan_answers_for_the_scanned_directory_only(
        self, tmp_path: Path, setup_root_tmp: Path, text: str
    ) -> None:
        """The file git tracks at the repository's root stays there, and is not the config of a directory below it."""
        main, worktree = tmp_path / "main", tmp_path / "wt"
        (main / "apps" / "new").mkdir(parents=True)
        (main / "apps" / "new" / "README.md").write_text("new", encoding="utf-8")
        init_git_project(main)
        _write(main, text)
        git(main, "add", ".")
        git(main, "commit", "-m", "config")
        git(main, "worktree", "add", str(worktree))
        seed_project_settings(main)
        if not text.startswith("broken"):
            load_config(main)
        assert (main / FILE).exists()

        app = create_app(project_dir=tmp_path)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(csrf_request_headers(client))
            scans = [
                await client.post("/api/setup/scan", json={"project_path": str(root / "apps" / "new")})
                for root in (main, worktree)
            ]
            root_scan = await client.post("/api/setup/scan", json={"project_path": str(main)})

        assert [(scan.status_code, scan.json().get("already_installed")) for scan in scans] == [(200, False)] * 2
        assert [scan.json()["existing_config"] for scan in scans] == [{}, {}]
        assert root_scan.status_code == (400 if text.startswith("broken") else 200), root_scan.text

    @pytest.mark.parametrize("cause", ["malformed", "database"])
    async def test_no_queue_route_acts_while_the_files_queue_is_not_imported(self, tmp_path: Path, cause: str) -> None:
        """A queue saved in the meantime would win over the one in the file, which would then be lost."""
        seed_project_settings(tmp_path)
        queue = "[supervisor]\ntask_queue = [10, 20]\n"
        app = create_app(project_dir=tmp_path)
        _write(tmp_path, queue + ("broken = = 1\n" if cause == "malformed" else ""))
        refused: list[tuple[int, str]] = []
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(csrf_request_headers(client))
            broken_database = patch("sqlalchemy.create_engine", _raise_operational_error)
            with broken_database if cause == "database" else contextlib.nullcontext():
                for method, path, body in (
                    ("GET", "", None),
                    ("PUT", "", {"issue_numbers": [30], "expected": []}),
                    ("POST", "", {"issue_number": 30}),
                    ("DELETE", "/10", None),
                    ("DELETE", "", None),
                ):
                    answer = await client.request(method, f"/api/supervisor/queue{path}", json=body)
                    refused.append((answer.status_code, answer.json()["detail"]))
            assert _rows(tmp_path) == {}
            _write(tmp_path, queue)
            read = await client.get("/api/supervisor/queue")

        detail = f"Could not import {FILE} into the settings database; run sova doctor"
        assert refused == [(400 if cause == "malformed" else 503, detail)] * 5
        assert read.json() == {"queue": [10, 20]}

    async def test_a_queue_write_that_creates_the_database_imports_the_files_queue_first(self, tmp_path: Path) -> None:
        app = create_app(project_dir=tmp_path)
        _write(tmp_path, "[supervisor]\ntask_queue = [10, 20]\n")
        assert not (tmp_path / ".claude" / "sova.db").exists()

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            client.headers.update(csrf_request_headers(client))
            order = {"issue_numbers": [30], "expected": []}
            refused = await client.put("/api/supervisor/queue", json=order)
            read = await client.get("/api/supervisor/queue")

        assert (refused.status_code, read.json()) == (409, {"queue": [10, 20]}), refused.text

    @pytest.mark.parametrize("has_database", [True, False])
    def test_a_cli_command_without_a_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_database: bool
    ) -> None:
        if has_database:
            seed_project_settings(tmp_path)
        _write(tmp_path, 'base_branch = "develop"\n')
        monkeypatch.chdir(tmp_path)

        with capture_logs():
            result = CliRunner().invoke(cli_app, ["config", "get", "base_branch"])

        assert (result.exit_code, result.stdout.strip()) == (0, "develop"), result.output
        assert (tmp_path / ARCHIVE_PATH).exists() is has_database
        assert (tmp_path / FILE).exists() is not has_database

    @pytest.mark.parametrize("is_multi", [False, True], ids=["single-project", "hub"])
    async def test_server_start_imports_before_anything_reads_a_setting(self, tmp_path: Path, is_multi: bool) -> None:
        project, broken = tmp_path / "project", tmp_path / "broken"
        for directory in (project, broken):
            directory.mkdir()
        _write(project, "[supervisor]\ntask_queue = [3, 1]\n")
        seed_project_settings(broken)
        _write(broken, "= broken\n")
        if is_multi:
            registry_mod.register_project(broken)
            registry_mod.register_project(project)
        seen: list[tuple[Path, list[int]]] = []

        async def recover(directory: Path) -> None:
            seen.append((directory, await db_loader.load_task_queue(directory)))

        app = create_app(project_dir=None if is_multi else project, multi_project=is_multi)
        with (
            patch("sova.dashboard.app.recover_stale_runs", recover),
            patch("sova.utils.logging.setup_logging"),
        ):
            async with app.router.lifespan_context(app):
                pass

        assert [entry for entry in seen if entry[0] != broken] == [(project, [3, 1])]
        assert broken not in [directory for directory, _queue in seen]
        assert (project / ARCHIVE_PATH).exists()
        assert (broken / FILE).exists()


# The old file's name is this module's business: every other module that needs it imports the constant. The archive
# is named once more as a path SOVA never commits.
_MAY_NAME_THE_FILE = {"config/legacy_toml.py", "git/artifact_exclusions.py"}
# Importing the constant is how a module would read or write the file unnoticed: these two only name it in a message
# (the `sova doctor` rows, a failed install).
_MAY_USE_THE_CONSTANT = {"config/legacy_toml.py", "config/loader.py", "cli/commands/project.py"}


@pytest.mark.parametrize(
    ("text", "allowed"), [(FILE, _MAY_NAME_THE_FILE), ("LEGACY_CONFIG_FILE", _MAY_USE_THE_CONSTANT)]
)
def test_only_the_import_names_the_file(text: str, allowed: set[str]) -> None:
    listed = git(SOVA_ROOT, "ls-files", "-co", "--exclude-standard", ".").splitlines()
    files = [name for name in listed if (SOVA_ROOT / name).is_file()]
    naming = {name for name in files if text.encode() in (SOVA_ROOT / name).read_bytes()}

    assert naming == allowed
