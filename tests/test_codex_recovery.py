"""Recovering the spend of Codex spawns a killed run never reported (issue #1395)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select
from structlog.testing import capture_logs

from sova.core.steps.base import StepResult
from sova.db.models import CostRecord, StepExecution, TaskRun
from sova.db.session import get_session
from sova.ipc import codex_recovery
from sova.ipc.codex import CodexStreamParser
from sova.ipc.codex_recovery import (
    RECOVERED_REASON,
    Reconciled,
    mark_recorded,
    reconcile_codex_spawns,
    reconcile_codex_spawns_safely,
    record_codex_session,
)
from sova.ipc.codex_rollout import codex_home, read_rollout_usage
from sova.ipc.runtime import AgentRuntime
from sova.llm.models import CostSource, StreamEvent
from tests.core_helpers import DummyStep, _make_ctx

pytestmark = pytest.mark.usefixtures("reset_db_rows", "migrated_db_from_template")

SID = "01a2325b-f464-75c0-8c03-d0bc6773a6b4"
SID_2 = "01a2325b-f464-75c0-8c03-d0bc6773a6b5"


def _warnings(logs: list[dict], event: str) -> list[object]:
    """The session ids the warnings named *event* in *logs* carry."""
    return [e.get("session_id") for e in logs if e["log_level"] == "warning" and e["event"] == event]


def _token_count(input_tokens: int, output_tokens: int, **extra: int) -> dict:
    total = {"input_tokens": input_tokens, "output_tokens": output_tokens, **extra}
    return {"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": total}}}


def _write_rollout(home: Path, session_id: str, lines: list[object], *, stamp: str = "2026-12-01T17-06-57") -> Path:
    day = home / "sessions" / "2026" / "12" / "01"
    day.mkdir(parents=True, exist_ok=True)
    path = day / f"rollout-{stamp}-{session_id}.jsonl"
    path.write_text(
        "".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines), encoding="utf-8"
    )
    return path


_FULL_ROLLOUT = [
    {"type": "session_meta", "payload": {"id": SID}},
    {"type": "turn_context", "payload": {"model": "gpt-5-codex"}},
    {"type": "event_msg", "payload": {"type": "token_count", "info": None}},
    _token_count(100, 10, cached_input_tokens=40, reasoning_output_tokens=3),
    _token_count(250, 30, cached_input_tokens=90, reasoning_output_tokens=0),
]


class TestReadRolloutUsage:
    def test_the_last_cumulative_total_and_model_are_read(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)

        usage = read_rollout_usage(SID, home=tmp_path)

        assert usage is not None
        assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) == (250, 30, 90)
        # A reported zero stays zero; it is not the same as an unreported figure.
        assert usage.reasoning_tokens == 0
        assert usage.model == "gpt-5-codex"

    def test_an_unreported_field_is_none(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, [_token_count(5, 1)])

        usage = read_rollout_usage(SID, home=tmp_path)

        assert usage is not None
        assert (usage.cache_read_tokens, usage.reasoning_tokens, usage.model) == (None, None, "")

    def test_a_final_line_cut_mid_write_keeps_the_last_complete_total(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, [_token_count(100, 10), '{"type": "event_msg", "payload": {"type": "tok'])

        usage = read_rollout_usage(SID, home=tmp_path)

        assert usage is not None
        assert (usage.input_tokens, usage.output_tokens) == (100, 10)

    def test_the_newest_of_several_files_for_one_session_is_used(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, [_token_count(999, 99)], stamp="2026-12-01T18-00-00")
        _write_rollout(tmp_path, SID, [_token_count(1, 1)], stamp="2026-12-01T09-00-00")

        usage = read_rollout_usage(SID, home=tmp_path)

        assert usage is not None
        assert usage.input_tokens == 999

    @pytest.mark.parametrize(
        "lines",
        [
            pytest.param([{"type": "session_meta", "payload": {"id": SID}}], id="no-token-count"),
            pytest.param([{"type": "event_msg", "payload": {"type": "token_count", "info": None}}], id="null-info"),
            pytest.param([_token_count(-1, 5)], id="unusable-total"),
            pytest.param(['{"type": "event_msg", "payl'], id="only-line-truncated"),
        ],
    )
    def test_a_rollout_with_no_usable_total_reads_as_none(self, tmp_path: Path, lines: list[object]) -> None:
        _write_rollout(tmp_path, SID, lines)

        assert read_rollout_usage(SID, home=tmp_path) is None

    def test_blank_non_object_and_payloadless_lines_are_ignored(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, ["", "[1, 2]", {"type": "event_msg", "payload": "x"}, _token_count(7, 2)])

        usage = read_rollout_usage(SID, home=tmp_path)

        assert usage is not None
        assert (usage.input_tokens, usage.output_tokens) == (7, 2)

    def test_find_rollout_a_failing_search_reads_as_none(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, [_token_count(1, 1)])

        with patch.object(Path, "glob", side_effect=OSError("denied")):
            assert read_rollout_usage(SID, home=tmp_path) is None

    def test_find_rollout_a_failing_resolve_reads_as_none(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, [_token_count(1, 1)])
        real_resolve = Path.resolve

        def _resolve(self: Path, strict: bool = False) -> Path:
            if self.name.startswith("rollout-"):
                raise OSError("loop")
            return real_resolve(self, strict)

        with patch.object(Path, "resolve", _resolve):
            assert read_rollout_usage(SID, home=tmp_path) is None

    def test_a_missing_rollout_reads_as_none(self, tmp_path: Path) -> None:
        with capture_logs() as logs:
            assert read_rollout_usage(SID, home=tmp_path) is None

        assert _warnings(logs, "codex_rollout.missing") == [SID]

    def test_a_final_line_cut_inside_a_multibyte_character_is_skipped(self, tmp_path: Path) -> None:
        path = _write_rollout(tmp_path, SID, [])
        cut = json.dumps({"type": "event_msg", "payload": {"text": "\u00e9"}}, ensure_ascii=False).encode()
        path.write_bytes(json.dumps(_token_count(3, 1)).encode() + b"\n" + cut[:-3] + b"\xc3")

        with capture_logs() as logs:
            usage = read_rollout_usage(SID, home=tmp_path)

        assert usage is not None
        assert (usage.input_tokens, usage.output_tokens) == (3, 1)
        assert _warnings(logs, "codex_rollout.unparsable_lines") == [SID]

    def test_a_rollout_with_only_undecodable_lines_reads_as_none(self, tmp_path: Path) -> None:
        path = _write_rollout(tmp_path, SID, [])
        path.write_bytes(b"\xff\xfe\n")

        with capture_logs() as logs:
            assert read_rollout_usage(SID, home=tmp_path) is None

        assert _warnings(logs, "codex_rollout.no_token_count") == [SID]

    @pytest.mark.parametrize("session_id", ["", "../../etc/passwd", "a/b", "*", "short"])
    def test_an_unsafe_session_id_reads_nothing(self, tmp_path: Path, session_id: str) -> None:
        with capture_logs() as logs:
            assert read_rollout_usage(session_id, home=tmp_path) is None

        # Rejected before any search: no "missing" warning claiming a file was looked for.
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == ["codex_rollout.invalid_session_id"]

    def test_the_last_total_of_a_rollout_longer_than_one_block_is_read(self, tmp_path: Path) -> None:
        # Many blocks of older events, so the backward scan crosses block boundaries mid-line.
        filler = {"type": "response_item", "payload": {"type": "message", "text": "x" * 1000}}
        lines: list[object] = [{"type": "turn_context", "payload": {"model": "gpt-old"}}, _token_count(1, 1)]
        lines += [filler] * 300
        lines += [{"type": "turn_context", "payload": {"model": "gpt-5-codex"}}, _token_count(4321, 77)]
        lines += [filler] * 100
        _write_rollout(tmp_path, SID, lines)

        usage = read_rollout_usage(SID, home=tmp_path)

        assert usage is not None
        assert (usage.input_tokens, usage.output_tokens, usage.model) == (4321, 77, "gpt-5-codex")

    def test_only_the_tail_up_to_the_scan_cap_is_read(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from sova.ipc import codex_rollout

        filler = {"type": "response_item", "payload": {"type": "message", "text": "x" * 1000}}
        _write_rollout(tmp_path, SID, [_token_count(5, 5)] + [filler] * 50)
        monkeypatch.setattr(codex_rollout, "MAX_SCAN_BYTES", 10_000)
        monkeypatch.setattr(codex_rollout, "_SCAN_CHUNK_BYTES", 4096)

        with capture_logs() as logs:
            assert read_rollout_usage(SID, home=tmp_path) is None

        assert _warnings(logs, "codex_rollout.no_token_count") == [SID]

    def test_a_rollout_linked_from_outside_the_codex_home_is_not_read(self, tmp_path: Path) -> None:
        outside = _write_rollout(tmp_path / "elsewhere", SID, [_token_count(5, 5)])
        home = tmp_path / "home"
        day = home / "sessions" / "2026" / "12" / "01"
        day.mkdir(parents=True)
        (day / outside.name).symlink_to(outside)

        assert read_rollout_usage(SID, home=home) is None

    def test_a_longer_id_ending_in_the_session_id_is_not_its_rollout(self, tmp_path: Path) -> None:
        short = "abcd1234"
        _write_rollout(tmp_path, f"ffff-{short}", [_token_count(9, 9)])

        with capture_logs() as logs:
            assert read_rollout_usage(short, home=tmp_path) is None

        # The id is valid, so it is the filename matcher that refused the longer id's file.
        assert _warnings(logs, "codex_rollout.invalid_session_id") == []
        assert _warnings(logs, "codex_rollout.missing") == [short]

    def test_a_name_without_the_codex_timestamp_is_not_read(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, [_token_count(9, 9)], stamp="not-a-stamp")

        assert read_rollout_usage(SID, home=tmp_path) is None

    def test_a_sessions_directory_symlinked_to_another_disk_is_read(self, tmp_path: Path) -> None:
        disk = tmp_path / "disk"
        _write_rollout(disk, SID, [_token_count(4, 2)])
        home = tmp_path / "home"
        home.mkdir()
        (home / "sessions").symlink_to(disk / "sessions")

        usage = read_rollout_usage(SID, home=home)

        assert usage is not None
        assert (usage.input_tokens, usage.output_tokens) == (4, 2)

    @pytest.mark.parametrize(
        ("env", "expected"),
        [({"CODEX_HOME": "/srv/codex"}, Path("/srv/codex")), ({}, None), ({"CODEX_HOME": " "}, None)],
    )
    def test_codex_home_follows_codex_home_else_the_default(self, env: dict, expected: Path | None) -> None:
        # None is the default, resolved here: the suite points HOME at a temporary directory per test.
        assert codex_home(env) == (expected if expected is not None else Path.home() / ".codex")


async def _seed_step(entries: list[dict] | None, *, step_name: str = "develop") -> tuple[int, int]:
    async with await get_session() as session, session.begin():
        run = TaskRun(issue_number="1395", role="developer", status="running")
        session.add(run)
        await session.flush()
        step = StepExecution(task_run_id=run.id, step_name=step_name, status="running", codex_sessions=entries)
        session.add(step)
        await session.flush()
        return run.id, step.id


def _entry(session_id: str, *, recorded: bool = False, cost_source: str = "subscription") -> dict:
    return {"session_id": session_id, "recorded": recorded, "model": "", "cost_source": cost_source}


async def _records() -> list[CostRecord]:
    async with await get_session() as session:
        return list((await session.scalars(select(CostRecord).order_by(CostRecord.id))).all())


async def _entries(step_id: int) -> list[dict] | None:
    async with await get_session() as session:
        return (await session.get(StepExecution, step_id)).codex_sessions


class TestReconcileCodexSpawns:
    async def test_an_unrecorded_spawn_gets_one_record_from_its_rollout(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, step_id = await _seed_step([_entry(SID)])

        assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled(records=1)

        [record] = await _records()
        assert (record.task_run_id, record.phase, record.issue, record.model) == (
            run_id,
            "develop",
            "1395",
            "gpt-5-codex",
        )
        assert (record.input_tokens, record.output_tokens) == (250, 30)
        assert (record.cache_read_tokens, record.cache_tokens, record.cache_write_tokens) == (90, 90, None)
        assert record.reasoning_tokens == 0
        assert (record.cost_usd, record.cost_source) == (Decimal("0"), "subscription")
        assert record.model_selection_reason.startswith(RECOVERED_REASON)
        assert SID in record.model_selection_reason
        assert (await _entries(step_id))[0]["recorded"] is True

    @pytest.mark.parametrize(
        ("model_cost", "expected"),
        [
            # 160 uncached input, 90 cached input and 30 output tokens at the pilot rates.
            (
                {
                    "gpt-5-codex": {
                        "input_cost_per_token": 2e-06,
                        "cache_read_input_token_cost": 1e-07,
                        "output_cost_per_token": 1e-05,
                    }
                },
                (Decimal("0.000629"), "estimated"),
            ),
            ({}, (Decimal("0"), "unknown")),
        ],
    )
    async def test_a_metered_spawn_is_priced_like_its_stream(
        self, tmp_path: Path, model_cost: dict, expected: tuple[Decimal, str]
    ) -> None:
        """Issue #1394: a recovered metered spawn carries the same estimate its turn.completed would have."""
        import sys
        import types

        litellm = types.ModuleType("litellm")
        litellm.model_cost = model_cost  # type: ignore[attr-defined]
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, _step_id = await _seed_step([_entry(SID, cost_source="estimated")])

        with patch.dict(sys.modules, {"litellm": litellm}):
            reconciled = await reconcile_codex_spawns(None, run_id, home=tmp_path)
        expected_cost, expected_source = expected
        assert reconciled == Reconciled(records=1, cost_usd=expected_cost)

        [record] = await _records()
        assert record.cost_usd == expected_cost
        assert record.cost_source == expected_source

    async def test_a_long_model_id_is_kept_whole_up_to_the_column_width(self, tmp_path: Path) -> None:
        """Recovered and live records of one session must share a model name (issue #1426), so no 50-char cut."""
        long_id = "ollama_chat/" + "q" * 53
        rollout = [
            {"type": "turn_context", "payload": {"model": long_id}} if "turn_context" in str(line) else line
            for line in _FULL_ROLLOUT
        ]
        _write_rollout(tmp_path, SID, rollout)
        run_id, _ = await _seed_step([_entry(SID)])

        assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled(records=1)

        [record] = await _records()
        assert record.model == long_id

    async def test_a_missing_rollout_writes_nothing_and_leaves_the_spawn_unrecorded(self, tmp_path: Path) -> None:
        run_id, step_id = await _seed_step([_entry(SID)])

        with capture_logs() as logs:
            assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled()

        assert _warnings(logs, "codex_rollout.missing") == [SID]

        assert await _records() == []
        assert (await _entries(step_id))[0]["recorded"] is False

    async def test_a_second_sweep_writes_no_duplicate(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, _step_id = await _seed_step([_entry(SID)])

        assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled(records=1)
        assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled()

        assert len(await _records()) == 1

    async def test_two_concurrent_sweeps_write_one_record(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The dashboard's recovery sweep and `sova run --resume` reconciling the same run at once. A file-backed
        # project database, so each sweep has its own connection and the write lock really serializes them (the
        # suite's shared in-memory database is one connection).
        from sova.db import session as db_session
        from sova.db.session import init_db_for_project

        monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
        project = tmp_path / "project"
        (project / ".claude").mkdir(parents=True)
        home = tmp_path / "codex"
        _write_rollout(home, SID, _FULL_ROLLOUT)
        url = db_session._get_database_url(project)
        try:
            await init_db_for_project(project)
            async with await get_session(project_dir=project) as session, session.begin():
                run = TaskRun(issue_number="1395", role="developer", status="running")
                session.add(run)
                await session.flush()
                session.add(StepExecution(task_run_id=run.id, step_name="develop", codex_sessions=[_entry(SID)]))
                run_id = run.id

            # Both sweeps have read the spawn as unrecorded before either opens its write transaction.
            from sova.ipc import codex_recovery

            both_ready = asyncio.Barrier(2)
            real_lock = codex_recovery.lock_codex_sessions

            async def _lock_after_both_read(*args: object) -> None:
                await both_ready.wait()
                await real_lock(*args)

            with patch.object(codex_recovery, "lock_codex_sessions", _lock_after_both_read):
                # Bounded: a regression where one sweep skips the lock leaves the other waiting on the barrier.
                written = await asyncio.wait_for(
                    asyncio.gather(
                        reconcile_codex_spawns(project, run_id, home=home),
                        reconcile_codex_spawns(project, run_id, home=home),
                    ),
                    timeout=5,
                )

            assert sorted(reconciled.records for reconciled in written) == [0, 1]
            async with await get_session(project_dir=project) as session:
                assert len((await session.scalars(select(CostRecord))).all()) == 1
                [step] = (await session.scalars(select(StepExecution))).all()
                assert step.codex_sessions[0]["recorded"] is True
        finally:
            cached = db_session._engines.pop(url, None)
            if cached is not None:
                await cached[0].dispose()

    async def test_each_spawn_of_a_step_is_recorded_once_and_a_recorded_one_is_skipped(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, [_token_count(10, 1)])
        _write_rollout(tmp_path, SID_2, [_token_count(20, 2)])
        third = "01a2325b-f464-75c0-8c03-d0bc6773a6b6"
        _write_rollout(tmp_path, third, [_token_count(30, 3)])
        run_id, step_id = await _seed_step([_entry(SID), _entry(SID_2), _entry(third, recorded=True)])

        assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled(records=2)

        assert sorted(r.input_tokens for r in await _records()) == [10, 20]
        assert [e["recorded"] for e in await _entries(step_id)] == [True, True, True]


class TestReconcileCodexSpawnsSafely:
    async def test_the_written_count_is_returned(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, _step_id = await _seed_step([_entry(SID)])

        assert await reconcile_codex_spawns_safely(None, run_id) == Reconciled(records=1)

        assert len(await _records()) == 1

    async def test_a_failing_reconcile_returns_none(self) -> None:
        failing = AsyncMock(side_effect=RuntimeError("db down"))
        with patch("sova.ipc.codex_recovery.reconcile_codex_spawns", failing):
            assert await reconcile_codex_spawns_safely(None, 7) is None

    async def test_a_reconcile_over_the_time_bound_returns_none(self) -> None:
        async def _slow(_project_dir: Path | None, _task_run_id: int, **_kwargs: object) -> Reconciled:
            await asyncio.sleep(10)
            return Reconciled(records=1)

        with (
            patch("sova.ipc.codex_recovery.RECONCILE_TIMEOUT_SECONDS", 0.01),
            patch("sova.ipc.codex_recovery.reconcile_codex_spawns", _slow),
        ):
            assert await reconcile_codex_spawns_safely(None, 7) is None

    async def test_an_outer_cancel_is_reraised(self) -> None:
        started = asyncio.Event()

        async def _blocking(_project_dir: Path | None, _task_run_id: int, **_kwargs: object) -> Reconciled:
            started.set()
            await asyncio.sleep(10)
            return Reconciled(records=1)

        with patch("sova.ipc.codex_recovery.reconcile_codex_spawns", _blocking):
            task = asyncio.create_task(reconcile_codex_spawns_safely(None, 7))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


async def test_reconcile_runs_safely_covers_every_run_a_few_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from sova.ipc import codex_recovery

    running = 0
    peak = 0
    seen: list[int] = []

    async def _reconcile(_project_dir: Path | None, task_run_id: int) -> int:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        seen.append(task_run_id)
        running -= 1
        return 0

    monkeypatch.setattr(codex_recovery, "RECONCILE_CONCURRENCY", 2)
    monkeypatch.setattr(codex_recovery, "reconcile_codex_spawns_safely", _reconcile)

    await codex_recovery.reconcile_runs_safely(None, [1, 2, 3, 4, 5])

    assert sorted(seen) == [1, 2, 3, 4, 5]
    assert peak == 2


class TestRecordCodexSession:
    async def test_a_session_is_added_once(self) -> None:
        _run_id, step_id = await _seed_step(None)

        assert await record_codex_session(None, step_id, SID, model="m", cost_source=CostSource.SUBSCRIPTION)
        assert await record_codex_session(None, step_id, SID)

        assert await _entries(step_id) == [
            {"session_id": SID, "recorded": False, "model": "m", "cost_source": "subscription"}
        ]

    async def test_a_transient_write_failure_is_retried(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _run_id, step_id = await _seed_step(None)
        monkeypatch.setattr(codex_recovery, "SESSION_WRITE_RETRY_DELAY_SECONDS", 0)
        real = codex_recovery.get_session
        calls: list[int] = []

        async def _flaky(*args: object, **kwargs: object):  # noqa: ANN202 (test double)
            calls.append(1)
            if len(calls) == 1:
                raise OSError("database is locked")
            return await real(*args, **kwargs)

        monkeypatch.setattr(codex_recovery, "get_session", _flaky)

        assert await record_codex_session(None, step_id, SID) is True

        assert len(calls) == 2
        assert [e["session_id"] for e in await _entries(step_id)] == [SID]

    async def test_a_write_that_keeps_failing_gives_up_after_the_bounded_tries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _run_id, step_id = await _seed_step(None)
        monkeypatch.setattr(codex_recovery, "SESSION_WRITE_RETRY_DELAY_SECONDS", 0)
        calls: list[int] = []

        async def _broken(*args: object, **kwargs: object):  # noqa: ANN202 (test double)
            calls.append(1)
            raise OSError("database is locked")

        monkeypatch.setattr(codex_recovery, "get_session", _broken)

        assert await record_codex_session(None, step_id, SID) is False

        assert len(calls) == codex_recovery.SESSION_WRITE_ATTEMPTS

    @pytest.mark.parametrize("session_id", ["", None, 12345678901, "../x/../y"])
    async def test_an_empty_or_malformed_session_id_writes_nothing(self, session_id: object) -> None:
        _run_id, step_id = await _seed_step(None)

        assert await record_codex_session(None, step_id, session_id) is False

        assert await _entries(step_id) is None


def test_mark_recorded_flags_only_sessions_that_reported_a_terminal_result() -> None:
    entries = [_entry(SID), _entry(SID_2)]

    assert [e["recorded"] for e in mark_recorded(entries, {SID})] == [True, False]
    assert mark_recorded(None, set()) is None


def test_mark_recorded_leaves_a_recorded_entry_for_a_billed_spawn_whose_write_has_not_landed() -> None:
    placeholder = {"session_id": SID, "recorded": True, "model": "", "cost_source": CostSource.UNKNOWN.value}
    assert mark_recorded(None, {SID}) == [placeholder]
    assert mark_recorded([_entry(SID_2)], {SID}) == [_entry(SID_2), placeholder]


async def test_a_session_write_landing_after_the_step_flagged_its_spawns_adds_nothing(tmp_path: Path) -> None:
    run_id, step_id = await _seed_step(None)
    async with await get_session() as session, session.begin():
        step = await session.get(StepExecution, step_id)
        step.codex_sessions = mark_recorded(step.codex_sessions, {SID})
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)

    assert await record_codex_session(None, step_id, SID)

    assert await _entries(step_id) == [
        {"session_id": SID, "recorded": True, "model": "", "cost_source": CostSource.UNKNOWN.value}
    ]
    assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled()


class _Proc:
    """A Codex process whose stream ends after the given lines: it exits cleanly after a completed turn, else it
    was killed."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self._exit = 0 if any('"turn.completed"' in line for line in lines) else -9
        self.returncode: int | None = None

    async def stdout_lines(self) -> AsyncIterator[str]:
        for line in self._lines:
            yield line

    async def stderr_lines(self) -> AsyncIterator[str]:
        return
        yield

    async def wait(self) -> int:
        self.returncode = self._exit
        return self._exit

    async def stop(self, timeout: float = 10.0, *, cause: str = "", requester: str = "") -> None:
        self.returncode = -9


class _CodexLikeRuntime(AgentRuntime):
    def __init__(self, lines: list[str]) -> None:
        super().__init__()
        self._lines = lines

    @property
    def name(self) -> str:
        return "codex"

    @property
    def honours_model_override(self) -> bool:
        return False

    async def spawn(self, prompt, cwd, **kwargs):  # noqa: ANN001, ANN003 (test double)
        return _Proc(self._lines)

    def create_stream_parser(self) -> CodexStreamParser:
        return CodexStreamParser(cost_source=CostSource.SUBSCRIPTION, model="gpt-5-codex")

    def parse_output(self, line: str) -> StreamEvent | None:
        raise AssertionError("the per-spawn parser is used")

    async def check_available(self) -> tuple[bool, str]:
        return True, "ok"


def _serialize_session_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the dispatch's session writes one at a time.

    The suite's in-memory database is one shared connection, where two concurrent write transactions collide; a
    real project database gives each its own connection, and the step lock serializes them there.
    """
    from sova.core import agent_dispatch

    lock = asyncio.Lock()

    async def _one_at_a_time(*args: object, **kwargs: object) -> bool:
        async with lock:
            return await record_codex_session(*args, **kwargs)

    monkeypatch.setattr(agent_dispatch, "record_codex_session", _one_at_a_time)


class TestDispatchRecordsTheSession:
    async def test_thread_started_is_persisted_before_the_spawn_dies(self, tmp_path: Path) -> None:
        from sova.core.agent_dispatch import _run_agent_process
        from sova.llm.errors import LLMInvocationError

        _run_id, step_id = await _seed_step(None)
        ctx = _make_ctx(tmp_path)
        ctx.step_exec_id = step_id
        runtime = _CodexLikeRuntime([json.dumps({"type": "thread.started", "thread_id": SID})])

        with pytest.raises(LLMInvocationError):
            await _run_agent_process(
                runtime, "p", cwd=tmp_path, model=None, fallback_model=None, max_budget_usd=None, timeout=5, ctx=ctx
            )
        # Started at thread.started and left on ctx for the engine to wait on.
        await asyncio.gather(*ctx.codex_session_writes)

        assert await _entries(step_id) == [
            {"session_id": SID, "recorded": False, "model": "gpt-5-codex", "cost_source": "subscription"}
        ]
        assert ctx.codex_sessions_billed == set()

    async def test_a_session_with_a_terminal_result_is_marked_billed(self, tmp_path: Path) -> None:
        from sova.core.agent_dispatch import _run_agent_process

        _run_id, step_id = await _seed_step(None)
        ctx = _make_ctx(tmp_path)
        ctx.step_exec_id = step_id
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 1}}),
        ]

        await _run_agent_process(
            _CodexLikeRuntime(lines),
            "p",
            cwd=tmp_path,
            model=None,
            fallback_model=None,
            max_budget_usd=None,
            timeout=5,
            ctx=ctx,
        )
        await asyncio.gather(*ctx.codex_session_writes)

        assert ctx.codex_sessions_billed == {SID}

    async def test_a_failed_turn_is_billed_by_the_dispatch_and_marked_billed(self, tmp_path: Path) -> None:
        from sova.core.agent_dispatch import _run_agent_process
        from sova.llm.errors import LLMInvocationError

        _run_id, step_id = await _seed_step(None)
        ctx = _make_ctx(tmp_path)
        ctx.step_exec_id = step_id
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps(
                {"type": "turn.failed", "error": {"message": "boom"}, "usage": {"input_tokens": 7, "output_tokens": 2}}
            ),
        ]
        runtime = _CodexLikeRuntime(lines)

        with pytest.raises(LLMInvocationError):
            await _run_agent_process(
                runtime,
                "p",
                cwd=tmp_path,
                model=None,
                fallback_model=None,
                max_budget_usd=None,
                timeout=5,
                ctx=ctx,
            )

        # The failed turn's tokens reach the step's own runtime CostRecord through ctx.add_usage(), so the spawn
        # is rightly billed and recovery must not record it a second time.
        assert ctx.codex_sessions_billed == {SID}
        assert ctx.runtime_usage is not None
        assert (ctx.runtime_usage.input_tokens, ctx.runtime_usage.output_tokens) == (7, 2)
        await asyncio.gather(*ctx.codex_session_writes)
        assert (await _entries(step_id))[0]["session_id"] == SID

    async def test_a_failed_turn_reporting_no_usage_leaves_its_spawn_to_recovery(self, tmp_path: Path) -> None:
        from sova.core.agent_dispatch import _run_agent_process
        from sova.llm.errors import LLMInvocationError

        _run_id, step_id = await _seed_step(None)
        ctx = _make_ctx(tmp_path)
        ctx.step_exec_id = step_id
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps({"type": "turn.failed", "error": {"message": "boom"}}),
        ]

        with pytest.raises(LLMInvocationError):
            await _run_agent_process(
                _CodexLikeRuntime(lines),
                "p",
                cwd=tmp_path,
                model=None,
                fallback_model=None,
                max_budget_usd=None,
                timeout=5,
                ctx=ctx,
            )
        await asyncio.gather(*ctx.codex_session_writes)

        # No tokens reached a CostRecord, so the rollout is the only source of this spawn's spend.
        assert ctx.codex_sessions_billed == set()
        assert ctx.codex_sessions_started == {SID}

    async def test_a_session_id_the_registration_rejects_is_never_marked_billed(self, tmp_path: Path) -> None:
        from sova.core.agent_dispatch import _run_agent_process

        _run_id, step_id = await _seed_step(None)
        ctx = _make_ctx(tmp_path)
        ctx.step_exec_id = step_id
        lines = [
            json.dumps({"type": "thread.started", "thread_id": "short"}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 1}}),
        ]

        result = await _run_agent_process(
            _CodexLikeRuntime(lines),
            "p",
            cwd=tmp_path,
            model=None,
            fallback_model=None,
            max_budget_usd=None,
            timeout=5,
            ctx=ctx,
        )

        # The turn's own tokens are still accounted; only the unusable id stays out of the billed set.
        assert (result.input_tokens, result.output_tokens) == (3, 1)
        assert ctx.codex_sessions_billed == set()
        assert await _entries(step_id) is None

    async def test_every_thread_of_a_spawn_with_a_terminal_result_is_marked_billed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.core.agent_dispatch import _run_agent_process

        _serialize_session_writes(monkeypatch)
        _run_id, step_id = await _seed_step(None)
        ctx = _make_ctx(tmp_path)
        ctx.step_exec_id = step_id
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 1}}),
            json.dumps({"type": "thread.started", "thread_id": SID_2}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 5, "output_tokens": 2}}),
        ]

        result = await _run_agent_process(
            _CodexLikeRuntime(lines),
            "p",
            cwd=tmp_path,
            model=None,
            fallback_model=None,
            max_budget_usd=None,
            timeout=5,
            ctx=ctx,
        )

        # Both threads' tokens are in the result the step bills, so neither may be recovered again.
        assert (result.input_tokens, result.output_tokens) == (8, 3)
        assert ctx.codex_sessions_billed == {SID, SID_2}
        await asyncio.gather(*ctx.codex_session_writes)
        assert [e["session_id"] for e in await _entries(step_id)] == [SID, SID_2]

    async def test_a_thread_cut_off_after_an_earlier_one_finished_stays_unbilled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.core.agent_dispatch import _run_agent_process

        _serialize_session_writes(monkeypatch)
        _run_id, step_id = await _seed_step(None)
        ctx = _make_ctx(tmp_path)
        ctx.step_exec_id = step_id
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 1}}),
            json.dumps({"type": "thread.started", "thread_id": SID_2}),
        ]

        await _run_agent_process(
            _CodexLikeRuntime(lines),
            "p",
            cwd=tmp_path,
            model=None,
            fallback_model=None,
            max_budget_usd=None,
            timeout=5,
            ctx=ctx,
        )
        await asyncio.gather(*ctx.codex_session_writes)

        assert ctx.codex_sessions_billed == {SID}
        assert ctx.codex_sessions_started == {SID, SID_2}
        await asyncio.gather(*ctx.codex_session_writes)
        assert [e["session_id"] for e in await _entries(step_id)] == [SID, SID_2]

    async def test_a_slow_session_write_never_holds_up_the_stream(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.core import agent_dispatch

        release = asyncio.Event()

        async def _blocked_write(*_args: object, **_kwargs: object) -> bool:
            await release.wait()
            return True

        monkeypatch.setattr(agent_dispatch, "record_codex_session", _blocked_write)
        _run_id, step_id = await _seed_step(None)
        ctx = _make_ctx(tmp_path)
        ctx.step_exec_id = step_id
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 1}}),
        ]

        result = await asyncio.wait_for(
            agent_dispatch._run_agent_process(
                _CodexLikeRuntime(lines),
                "p",
                cwd=tmp_path,
                model=None,
                fallback_model=None,
                max_budget_usd=None,
                timeout=5,
                ctx=ctx,
            ),
            1,
        )

        assert result.input_tokens == 3
        # Left to the engine to wait on, never cancelled: a cancel can still lose the race with its commit.
        [write] = ctx.codex_session_writes
        assert not write.done()
        release.set()
        assert await asyncio.wait_for(write, 1) is True
        assert ctx.codex_sessions_billed == {SID}
        assert ctx.codex_sessions_started == {SID}


class _DispatchingStep(DummyStep):
    """Runs one Codex-like spawn of *lines* through the real dispatch and bills its result the way steps do."""

    max_retries = 0

    def __init__(self, lines: list[str], *, swallow: bool = False) -> None:
        super().__init__(name="develop")
        self._lines = lines
        self._swallow = swallow

    async def execute(self, ctx):  # noqa: ANN001, ANN201 (test double)
        from sova.core.agent_dispatch import _run_agent_process
        from sova.llm.errors import LLMInvocationError

        runtime = _CodexLikeRuntime(self._lines)
        try:
            result = await _run_agent_process(
                runtime,
                "p",
                cwd=ctx.project_dir,
                model=None,
                fallback_model=None,
                max_budget_usd=None,
                timeout=5,
                ctx=ctx,
            )
        except LLMInvocationError:
            if not self._swallow:
                raise
            return StepResult(success=True, summary="spawn died")
        result.runtime_name = runtime.name
        ctx.add_usage(result)
        return StepResult(success=True, summary="ok")


def _gated_session_write(monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Hold every dispatch session write until the returned event is set, then run the real write."""
    from sova.core import agent_dispatch

    release = asyncio.Event()

    async def _gated(*args: object, **kwargs: object) -> bool:
        await release.wait()
        return await record_codex_session(*args, **kwargs)

    monkeypatch.setattr(agent_dispatch, "record_codex_session", _gated)
    return release


def _release_at_settlement(monkeypatch: pytest.MonkeyPatch, target: object, release: asyncio.Event) -> None:
    """Set *release* only once *target* (a module) reaches ``settle_session_writes()``, which then runs for real."""
    real = target.settle_session_writes

    async def _settle(writes: list[asyncio.Task[bool]]) -> None:
        asyncio.get_running_loop().call_soon(release.set)
        await real(writes)

    monkeypatch.setattr(target, "settle_session_writes", _settle)


async def _develop_step() -> StepExecution:
    async with await get_session() as session:
        return (await session.scalars(select(StepExecution).where(StepExecution.step_name == "develop"))).one()


class TestEngineSettlesSessionWrites:
    async def test_an_unbilled_spawn_whose_write_is_still_pending_is_recovered_when_its_step_ends(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.core import workflow as workflow_module
        from sova.core.workflow import WorkflowEngine

        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        release = _gated_session_write(monkeypatch)
        _release_at_settlement(monkeypatch, workflow_module, release)
        ctx = _make_ctx(tmp_path)
        step = _DispatchingStep([json.dumps({"type": "thread.started", "thread_id": SID})], swallow=True)

        await WorkflowEngine(steps=[step], ctx=ctx).run()

        # The engine waited for the write before its step-completion reconcile, which found the entry.
        recovered = [r for r in await _records() if (r.model_selection_reason or "").startswith(RECOVERED_REASON)]
        assert [(r.input_tokens, r.output_tokens) for r in recovered] == [(250, 30)]
        assert [(e["session_id"], e["recorded"]) for e in (await _develop_step()).codex_sessions] == [(SID, True)]

    async def test_an_unbilled_spawn_whose_write_outlives_the_settle_bound_is_recovered_when_it_lands(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.core.workflow import WorkflowEngine

        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        monkeypatch.setattr(codex_recovery, "SESSION_WRITE_TIMEOUT_SECONDS", 0.05)
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        release = _gated_session_write(monkeypatch)
        ctx = _make_ctx(tmp_path)
        step = _DispatchingStep([json.dumps({"type": "thread.started", "thread_id": SID})], swallow=True)

        await WorkflowEngine(steps=[step], ctx=ctx).run()
        [write] = ctx.codex_session_writes
        assert not write.done()
        assert await _records() == []
        release.set()
        assert await asyncio.wait_for(write, 5) is True

        async def _recovered() -> list[CostRecord]:
            while not (
                found := [r for r in await _records() if (r.model_selection_reason or "").startswith(RECOVERED_REASON)]
            ):
                await asyncio.sleep(0.02)
            return found

        recovered = await asyncio.wait_for(_recovered(), 5)
        assert [(r.input_tokens, r.output_tokens) for r in recovered] == [(250, 30)]

    async def test_a_failed_step_update_does_not_stop_the_spawn_being_recovered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.core.workflow import WorkflowEngine

        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        ctx = _make_ctx(tmp_path)
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 1}}),
        ]

        async def _rolled_back(*args: object, **kwargs: object) -> None:
            raise RuntimeError("transaction rolled back")

        monkeypatch.setattr(WorkflowEngine, "_update_step_execution", _rolled_back)

        await WorkflowEngine(steps=[_DispatchingStep(lines)], ctx=ctx).run()

        # The in-memory billed set says SID was billed, but nothing committed: the rollout is the only record.
        recovered = [r for r in await _records() if (r.model_selection_reason or "").startswith(RECOVERED_REASON)]
        assert [(r.input_tokens, r.output_tokens) for r in recovered] == [(250, 30)]

    async def test_a_billed_spawn_whose_write_lands_after_its_step_ended_is_never_recovered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.core.workflow import WorkflowEngine
        from sova.ipc import codex_recovery

        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        monkeypatch.setattr(codex_recovery, "SESSION_WRITE_TIMEOUT_SECONDS", 0.05)
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        release = _gated_session_write(monkeypatch)
        ctx = _make_ctx(tmp_path)
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 3, "output_tokens": 1}}),
        ]

        await WorkflowEngine(steps=[_DispatchingStep(lines)], ctx=ctx).run()
        [write] = ctx.codex_session_writes
        assert not write.done()
        release.set()
        assert await asyncio.wait_for(write, 5) is True

        step = await _develop_step()
        assert step.codex_sessions == [
            {"session_id": SID, "recorded": True, "model": "", "cost_source": CostSource.UNKNOWN.value}
        ]
        assert await reconcile_codex_spawns(None, step.task_run_id, home=tmp_path) == Reconciled()
        assert [(r.input_tokens, r.output_tokens) for r in await _records()] == [(3, 1)]

    async def test_a_failed_turn_is_persisted_by_the_failing_step_and_never_recovered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from sova.core.workflow import WorkflowEngine

        monkeypatch.setenv("CODEX_HOME", str(tmp_path))
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        ctx = _make_ctx(tmp_path)
        lines = [
            json.dumps({"type": "thread.started", "thread_id": SID}),
            json.dumps(
                {"type": "turn.failed", "error": {"message": "boom"}, "usage": {"input_tokens": 7, "output_tokens": 2}}
            ),
        ]

        await WorkflowEngine(steps=[_DispatchingStep(lines)], ctx=ctx).run()

        step = await _develop_step()
        assert step.status == "failed"
        records = await _records()
        assert [(r.input_tokens, r.output_tokens) for r in records] == [(7, 2)]
        assert not any((r.model_selection_reason or "").startswith(RECOVERED_REASON) for r in records)
        assert [(e["session_id"], e["recorded"]) for e in step.codex_sessions] == [(SID, True)]


class _SpawningStep(DummyStep):
    """Records two Codex sessions on its own StepExecution; only the first reached a terminal result."""

    async def execute(self, ctx):  # noqa: ANN001, ANN201 (test double)
        await record_codex_session(ctx.project_dir, ctx.step_exec_id, SID)
        await record_codex_session(ctx.project_dir, ctx.step_exec_id, SID_2)
        ctx.codex_sessions_started.update({SID, SID_2})
        ctx.codex_sessions_billed.add(SID)
        return StepResult(success=True, summary="ok")


async def test_a_finished_step_flags_only_its_billed_spawns_recorded(tmp_path: Path) -> None:
    from sova.core.workflow import WorkflowEngine

    ctx = _make_ctx(tmp_path)
    engine = WorkflowEngine(steps=[_SpawningStep(name="develop")], ctx=ctx)
    await engine.run()

    async with await get_session() as session:
        step = (await session.scalars(select(StepExecution).where(StepExecution.step_name == "develop"))).one()
    assert [(e["session_id"], e["recorded"]) for e in step.codex_sessions] == [(SID, True), (SID_2, False)]
    assert ctx.step_exec_id is None


async def test_a_finished_step_recovers_the_spawn_it_never_billed(tmp_path: Path, monkeypatch) -> None:
    from sova.core.workflow import WorkflowEngine

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID_2, _FULL_ROLLOUT)
    ctx = _make_ctx(tmp_path)
    engine = WorkflowEngine(steps=[_SpawningStep(name="develop")], ctx=ctx)
    await engine.run()

    recovered = [r for r in await _records() if (r.model_selection_reason or "").startswith(RECOVERED_REASON)]
    assert [(r.input_tokens, SID_2 in r.model_selection_reason) for r in recovered] == [(250, True)]
    async with await get_session() as session:
        step = (await session.scalars(select(StepExecution).where(StepExecution.step_name == "develop"))).one()
    assert [(e["session_id"], e["recorded"]) for e in step.codex_sessions] == [(SID, True), (SID_2, True)]


async def test_a_resumed_run_is_reconciled_before_it_continues(tmp_path: Path, monkeypatch) -> None:
    from sova.cli.commands.run import _run_workflow
    from sova.config.models import ProjectConfig

    class _Dispatched(Exception):
        pass

    async def _dispatch(*args: object, **kwargs: object) -> None:
        # The dispatch boundary: by now the interrupted run's spawn must already have its recovered record.
        dispatched_with.extend(await _records())
        raise _Dispatched

    dispatched_with: list[CostRecord] = []
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, _step_id = await _seed_step([_entry(SID)])
    async with await get_session() as session, session.begin():
        (await session.get(TaskRun, run_id)).status = "interrupted"
    with (
        patch("sova.cli.commands.run.load_config", return_value=ProjectConfig(github_repo="o/r")),
        patch("sova.adapters.create_adapter", return_value=AsyncMock()),
        patch("sova.db.session.init_db", new=AsyncMock()),
        patch("sova.utils.logging.setup_logging"),
        patch("sova.roles.dispatcher.dispatch", new=_dispatch),
        pytest.raises(_Dispatched),
    ):
        await _run_workflow("1395", project_dir=tmp_path, role_name=None, force=False, resume_run_id=run_id)

    assert [(r.task_run_id, r.input_tokens) for r in dispatched_with] == [(run_id, 250)]


async def test_a_sigterm_shutdown_records_the_interrupted_spawn(tmp_path: Path, monkeypatch) -> None:
    from sova.cli.commands.run import _handle_sigterm_shutdown
    from sova.core.context import TokenUsage

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    # SID finished a turn (its tokens only in ctx.runtime_usage: the cancelled step never wrote its records), SID_2
    # was still running when SIGTERM arrived.
    _write_rollout(tmp_path, SID, [_token_count(40, 4)])
    _write_rollout(tmp_path, SID_2, _FULL_ROLLOUT)
    run_id, step_id = await _seed_step([_entry(SID), _entry(SID_2)])
    ctx = _make_ctx(tmp_path)
    ctx.project_dir = None
    ctx.codex_sessions_started = {SID, SID_2}
    ctx.codex_sessions_billed = {SID}
    ctx.runtime_usage = TokenUsage(input_tokens=40, output_tokens=4)

    await _handle_sigterm_shutdown(ctx, run_id)

    records = [r for r in await _records() if r.task_run_id == run_id]
    # Each spawn counted once: neither the billed one twice (runtime_usage and rollout) nor the in-flight one lost.
    assert sum(r.input_tokens for r in records) == 40 + 250
    assert sorted(r.input_tokens for r in records) == [40, 250]
    # The cancelled step wrote no records of its own, so both come from the rollouts, one each.
    assert all(r.model_selection_reason.startswith(RECOVERED_REASON) for r in records)
    assert [e["recorded"] for e in await _entries(step_id)] == [True, True]


async def test_a_sigterm_shutdown_waits_for_a_pending_session_write(tmp_path: Path, monkeypatch) -> None:
    from sova.cli.commands.run import _handle_sigterm_shutdown
    from sova.ipc import codex_recovery

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, step_id = await _seed_step(None)
    release = asyncio.Event()

    async def _late_write() -> bool:
        await release.wait()
        return await record_codex_session(None, step_id, SID)

    ctx = _make_ctx(tmp_path)
    ctx.project_dir = None
    ctx.codex_session_writes = [asyncio.create_task(_late_write())]
    _release_at_settlement(monkeypatch, codex_recovery, release)

    await _handle_sigterm_shutdown(ctx, run_id)

    [record] = await _records()
    assert (record.task_run_id, record.input_tokens) == (run_id, 250)


async def test_recovering_a_dead_run_records_its_interrupted_spawn(tmp_path: Path, monkeypatch) -> None:
    from sova.runs.recovery import recover_stale_runs

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, _step_id = await _seed_step([_entry(SID)])
    with (
        patch("sova.runs.recovery._get_managed_run_ids", return_value=(set(), True)),
        patch("sova.runs.recovery._find_completion_handoff", return_value=None),
        patch("sova.runs.recovery._derive_finished_outcome", new=AsyncMock(return_value=None)),
        patch("sova.runs.recovery.rollback_issue_state", new=AsyncMock()),
    ):
        interrupted = await recover_stale_runs()
        async with await get_session() as session:
            assert (await session.get(TaskRun, run_id)).status != "running"
        await recover_stale_runs()

    # The second sweep no longer sees the run; a resume of it reconciles again and must find nothing to write.
    assert await reconcile_codex_spawns_safely(None, run_id) == Reconciled()
    assert [r["run_id"] for r in interrupted] == [run_id]
    [record] = await _records()
    assert (record.task_run_id, record.input_tokens, record.model) == (run_id, 250, "gpt-5-codex")


async def test_a_finished_run_with_an_unrecorded_session_is_picked_for_a_retry(tmp_path: Path) -> None:
    from datetime import datetime, timezone

    from sova.ipc.codex_recovery import runs_pending_recovery

    pending_id, _ = await _seed_step([_entry(SID)])
    recorded_id, _ = await _seed_step([_entry(SID_2, recorded=True)])
    live_id, _ = await _seed_step([_entry(SID)])
    async with await get_session() as session, session.begin():
        for run_id in (pending_id, recorded_id):
            (await session.get(TaskRun, run_id)).ended_at = datetime.now(timezone.utc)

    assert await runs_pending_recovery(None) == [pending_id]
    assert await runs_pending_recovery(None, exclude=[pending_id]) == []
    assert live_id not in await runs_pending_recovery(None)


async def test_the_stale_run_sweep_retries_a_finished_run_whose_recovery_failed(tmp_path: Path, monkeypatch) -> None:
    from datetime import datetime, timezone

    from sova.runs.recovery import recover_stale_runs

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, _step_id = await _seed_step([_entry(SID)])
    async with await get_session() as session, session.begin():
        run = await session.get(TaskRun, run_id)
        run.status, run.ended_at = "interrupted", datetime.now(timezone.utc)

    with patch("sova.runs.recovery._get_managed_run_ids", return_value=(set(), True)):
        assert await recover_stale_runs() == []

    [record] = await _records()
    assert (record.task_run_id, record.input_tokens) == (run_id, 250)


# The pilot rates for the rollout's model: _FULL_ROLLOUT's 160 uncached, 90 cached and 30 output tokens cost $0.000629.
_RECOVERED_COST = Decimal("0.000629")


@pytest.fixture
def priced_codex_model() -> Iterator[None]:
    import sys
    import types

    litellm = types.ModuleType("litellm")
    litellm.model_cost = {  # type: ignore[attr-defined]
        "gpt-5-codex": {
            "input_cost_per_token": 2e-06,
            "cache_read_input_token_cost": 1e-07,
            "output_cost_per_token": 1e-05,
        }
    }
    with patch.dict(sys.modules, {"litellm": litellm}):
        yield


@pytest.mark.usefixtures("priced_codex_model")
class TestRecoveredCostReachesTheBudgetTotals:
    """Recovered dollars join the run and lifecycle totals once, in the commit that flags the spawn recorded."""

    async def _seed_linked_run(self, entries: list[dict]) -> tuple[int, int]:
        from sova.db.models import IssueLifecycle

        async with await get_session() as session, session.begin():
            lifecycle = IssueLifecycle(issue_number="1395", total_cost_usd=Decimal("2"))
            session.add(lifecycle)
            await session.flush()
            run = TaskRun(
                issue_number="1395",
                role="developer",
                status="running",
                total_cost_usd=Decimal("1"),
                lifecycle_id=lifecycle.id,
            )
            session.add(run)
            await session.flush()
            session.add(
                StepExecution(task_run_id=run.id, step_name="develop", status="running", codex_sessions=entries)
            )
            return run.id, lifecycle.id

    async def _totals(self, run_id: int, lifecycle_id: int) -> tuple[Decimal, Decimal]:
        from sova.db.models import IssueLifecycle

        async with await get_session() as session:
            run = await session.get(TaskRun, run_id)
            lifecycle = await session.get(IssueLifecycle, lifecycle_id)
            return Decimal(run.total_cost_usd), Decimal(lifecycle.total_cost_usd)

    async def test_recovered_dollars_are_added_to_both_totals_once(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, lifecycle_id = await self._seed_linked_run([_entry(SID, cost_source="estimated")])

        first = await reconcile_codex_spawns(None, run_id, home=tmp_path)
        second = await reconcile_codex_spawns(None, run_id, home=tmp_path)

        assert first == Reconciled(records=1, cost_usd=_RECOVERED_COST)
        assert second == Reconciled()
        run_total, lifecycle_total = await self._totals(run_id, lifecycle_id)
        assert run_total == Decimal("1") + _RECOVERED_COST
        assert lifecycle_total == Decimal("2") + _RECOVERED_COST

    async def test_a_counted_session_gets_its_record_but_not_its_dollars(self, tmp_path: Path) -> None:
        """A session the caller's context already billed (its step transaction rolled back) is not counted twice."""
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        _write_rollout(tmp_path, SID_2, _FULL_ROLLOUT)
        run_id, lifecycle_id = await self._seed_linked_run(
            [_entry(SID, cost_source="estimated"), _entry(SID_2, cost_source="estimated")]
        )

        reconciled = await reconcile_codex_spawns(None, run_id, home=tmp_path, counted=frozenset({SID}))

        assert reconciled == Reconciled(records=2, cost_usd=_RECOVERED_COST)
        assert [record.cost_usd for record in await _records()] == [_RECOVERED_COST, _RECOVERED_COST]
        # SID reaches the run row only (its stream dollars are in the context), SID_2 both totals.
        assert await self._totals(run_id, lifecycle_id) == (
            Decimal("1") + 2 * _RECOVERED_COST,
            Decimal("2") + _RECOVERED_COST,
        )

    async def test_a_session_counted_only_in_context_reaches_the_run_row_but_not_the_lifecycle(
        self, tmp_path: Path
    ) -> None:
        """Its dollars are in the caller's context, not yet in the run row: a crash before the next write loses them.

        The step transaction rolled back, so the durable ``counted`` flag was never written. The reconcile adds the
        recovered figure to the run row alone (the lifecycle gets stream spend from the dashboard's finalize), and
        gives the context nothing to add again.
        """
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, lifecycle_id = await self._seed_linked_run([_entry(SID, cost_source="estimated")])
        recovered: list[Decimal] = []

        reconciled = await reconcile_codex_spawns(
            None, run_id, home=tmp_path, counted=frozenset({SID}), on_recovered=recovered.append
        )

        assert reconciled == Reconciled(records=1)
        assert recovered == []
        assert await self._totals(run_id, lifecycle_id) == (Decimal("1") + _RECOVERED_COST, Decimal("2"))
        assert await reconcile_codex_spawns(None, run_id, home=tmp_path, counted=frozenset({SID})) == Reconciled()

    async def test_a_free_recovery_leaves_the_totals_alone(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, lifecycle_id = await self._seed_linked_run([_entry(SID, cost_source="subscription")])

        assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled(records=1)

        assert await self._totals(run_id, lifecycle_id) == (Decimal("1"), Decimal("2"))

    async def test_a_run_without_a_lifecycle_still_gets_the_recovered_dollars(self, tmp_path: Path) -> None:
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, _step_id = await _seed_step([_entry(SID, cost_source="estimated")])

        await reconcile_codex_spawns(None, run_id, home=tmp_path)

        async with await get_session() as session:
            assert Decimal((await session.get(TaskRun, run_id)).total_cost_usd) == _RECOVERED_COST

    async def test_a_failed_commit_adds_neither_records_nor_dollars(self, tmp_path: Path) -> None:
        from sqlalchemy.exc import OperationalError

        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, lifecycle_id = await self._seed_linked_run([_entry(SID, cost_source="estimated")])

        async def _fail_after_totals(*args: object, **kwargs: object) -> None:
            await real_add(*args, **kwargs)
            raise OperationalError("UPDATE", {}, Exception("disk I/O error"))

        real_add = codex_recovery._add_to_run_totals
        with (
            patch.object(codex_recovery, "_add_to_run_totals", _fail_after_totals),
            pytest.raises(OperationalError),
        ):
            await reconcile_codex_spawns(None, run_id, home=tmp_path)

        assert await self._totals(run_id, lifecycle_id) == (Decimal("1"), Decimal("2"))
        assert await _records() == []


class _MeteredSpawningStep(DummyStep):
    """Starts one metered Codex spawn that never reaches a terminal result."""

    async def execute(self, ctx):  # noqa: ANN001, ANN201 (test double)
        await record_codex_session(ctx.project_dir, ctx.step_exec_id, SID, cost_source=CostSource.ESTIMATED)
        ctx.codex_sessions_started.add(SID)
        return StepResult(success=True, summary="ok")


@pytest.mark.usefixtures("priced_codex_model")
async def test_a_finished_step_counts_the_recovered_cost_in_the_context_and_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sova.core.workflow import WorkflowEngine

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    ctx = _make_ctx(tmp_path)
    engine = WorkflowEngine(steps=[_MeteredSpawningStep(name="develop")], ctx=ctx)
    await engine.run()

    assert ctx.cost_usd == _RECOVERED_COST
    async with await get_session() as session:
        [run] = (await session.scalars(select(TaskRun))).all()
    # The engine's later writes of the run total come from ctx, so they keep the recovered dollars.
    assert Decimal(run.total_cost_usd) == _RECOVERED_COST


class TestLateReconcileCost:
    """A reconcile that lands after the step adds its recovered dollars to the run's context, and nothing else does."""

    def _engine(self, tmp_path: Path):  # noqa: ANN202 (test helper)
        from sova.core.workflow import WorkflowEngine

        return WorkflowEngine(steps=[], ctx=_make_ctx(tmp_path))

    async def test_a_reconcile_hands_its_dollars_to_the_context_and_skips_what_the_run_billed(
        self, tmp_path: Path
    ) -> None:
        engine = self._engine(tmp_path)
        engine._ctx.codex_sessions_counted.add(SID)
        reconcile = AsyncMock(return_value=Reconciled(records=1, cost_usd=Decimal("0.5")))

        with patch("sova.core.workflow.reconcile_codex_spawns_safely", reconcile):
            await engine._reconcile(None, 7)

        assert reconcile.call_args.kwargs["counted"] == frozenset({SID})
        assert reconcile.call_args.kwargs["on_recovered"] == engine._ctx.add_recovered_cost

    @pytest.mark.usefixtures("priced_codex_model")
    @pytest.mark.parametrize("reconcile_first", [True, False], ids=["reconcile-then-write", "write-then-reconcile"])
    async def test_a_run_total_write_and_a_reconcile_keep_each_others_dollars(
        self, tmp_path: Path, reconcile_first: bool
    ) -> None:
        """The engine assigns the total from ctx and a reconcile increments it: neither order drops or doubles."""
        from sova.core.state import TaskStatus

        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, _step_id = await _seed_step([_entry(SID, cost_source="estimated")])
        engine = self._engine(tmp_path)
        engine._task_run_id = run_id
        engine._ctx.add_cost(Decimal("0.1"))

        async def _reconcile() -> None:
            await reconcile_codex_spawns(None, run_id, home=tmp_path, on_recovered=engine._ctx.add_recovered_cost)

        if reconcile_first:
            await _reconcile()
            await engine._update_task_run_status(TaskStatus.DONE)
        else:
            await engine._update_task_run_status(TaskStatus.RUNNING)
            await _reconcile()
        await engine._finalize_task_run()

        assert engine._ctx.cost_usd == Decimal("0.1") + _RECOVERED_COST
        async with await get_session() as session:
            assert Decimal((await session.get(TaskRun, run_id)).total_cost_usd) == Decimal("0.1") + _RECOVERED_COST

    async def test_a_run_total_write_reads_the_context_only_under_the_lock(self, tmp_path: Path) -> None:
        """A reconcile adds to ctx before it commits, so a value read before the lock could miss committed dollars."""
        run_id, _step_id = await _seed_step(None)
        order: list[str] = []
        real_lock = codex_recovery.lock_run_cost

        async def _lock(*args: object) -> None:
            await real_lock(*args)
            order.append("lock")

        def _own_cost() -> Decimal:
            order.append("read")
            return Decimal("0.3")

        with patch.object(codex_recovery, "lock_run_cost", _lock):
            async with await get_session() as session, session.begin():
                await codex_recovery.write_run_cost(session, run_id, _own_cost)

        assert order == ["lock", "read"]

    @pytest.mark.usefixtures("priced_codex_model")
    async def test_a_failed_commit_takes_the_dollars_back_out_of_the_context(self, tmp_path: Path) -> None:
        from sqlalchemy.exc import OperationalError
        from sqlalchemy.orm import SessionTransaction

        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, _step_id = await _seed_step([_entry(SID, cost_source="estimated")])
        engine = self._engine(tmp_path)
        seen: list[Decimal] = []
        # Installed by the callback, so only the reconcile's own commit (the next one) fails.
        failing_commit = patch.object(
            SessionTransaction, "commit", side_effect=OperationalError("COMMIT", {}, Exception("disk full"))
        )

        def _on_recovered(amount: Decimal) -> None:
            engine._ctx.add_recovered_cost(amount)
            seen.append(engine._ctx.cost_usd)
            if amount > 0:
                failing_commit.start()

        try:
            with pytest.raises(OperationalError):
                await reconcile_codex_spawns(None, run_id, home=tmp_path, on_recovered=_on_recovered)
        finally:
            failing_commit.stop()

        assert seen == [_RECOVERED_COST, Decimal("0")]
        assert (engine._ctx.cost_usd, engine._ctx.recovered_cost_usd) == (Decimal("0"), Decimal("0"))

    @pytest.mark.usefixtures("priced_codex_model")
    async def test_a_cancelled_reconcile_takes_the_dollars_back_out_of_the_context(self, tmp_path: Path) -> None:
        """A timeout cancels the reconcile between its ctx add and its commit: the compensation still runs."""
        _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
        run_id, _step_id = await _seed_step([_entry(SID, cost_source="estimated")])
        engine = self._engine(tmp_path)

        from sqlalchemy.orm import SessionTransaction

        # Installed by the callback, so only the reconcile's own commit (the next one) is cancelled.
        cancelled_commit = patch.object(SessionTransaction, "commit", side_effect=asyncio.CancelledError)

        def _on_recovered(amount: Decimal) -> None:
            engine._ctx.add_recovered_cost(amount)
            if amount > 0:
                cancelled_commit.start()

        try:
            with pytest.raises(asyncio.CancelledError):
                await reconcile_codex_spawns(None, run_id, home=tmp_path, on_recovered=_on_recovered)
        finally:
            cancelled_commit.stop()

        assert (engine._ctx.cost_usd, engine._ctx.recovered_cost_usd) == (Decimal("0"), Decimal("0"))

    async def test_a_recovery_during_a_step_attempt_is_not_that_steps_spend(self, tmp_path: Path) -> None:
        """A late reconcile landing mid-attempt already wrote its own record; the step's delta leaves it out."""

        class _Step(DummyStep):
            async def execute(self, ctx):  # noqa: ANN001, ANN201 (test double)
                ctx.add_cost(Decimal("0.1"))
                ctx.add_recovered_cost(Decimal("0.5"))
                return StepResult(success=True, summary="ok")

        engine = self._engine(tmp_path)

        result = await engine._run_step_with_timeout(_Step(name="develop"))

        assert result.cost_usd == Decimal("0.1")
        assert engine._ctx.cost_usd == Decimal("0.6")


class _BilledMeteredStep(DummyStep):
    """A metered Codex spawn whose stream reached its terminal result, billed into ctx like a real dispatch."""

    async def execute(self, ctx):  # noqa: ANN001, ANN201 (test double)
        await record_codex_session(ctx.project_dir, ctx.step_exec_id, SID, cost_source=CostSource.ESTIMATED)
        ctx.codex_sessions_started.add(SID)
        ctx.codex_sessions_billed.add(SID)
        ctx.codex_sessions_counted.add(SID)
        ctx.add_cost(_RECOVERED_COST)
        return StepResult(success=True, summary="ok")


async def _seed_linked_engine_run() -> tuple[int, int]:
    """A TaskRun linked to an IssueLifecycle already holding $2, for an engine run to write into."""
    from sova.db.models import IssueLifecycle

    async with await get_session() as session, session.begin():
        lifecycle = IssueLifecycle(issue_number="42", total_cost_usd=Decimal("2"))
        session.add(lifecycle)
        await session.flush()
        run = TaskRun(issue_number="42", role="developer", status="running", lifecycle_id=lifecycle.id)
        session.add(run)
        await session.flush()
        return run.id, lifecycle.id


async def _lifecycle_total(lifecycle_id: int) -> Decimal:
    from sova.db.models import IssueLifecycle

    async with await get_session() as session:
        return Decimal((await session.get(IssueLifecycle, lifecycle_id)).total_cost_usd)


@pytest.mark.usefixtures("priced_codex_model")
async def test_a_billed_spawn_is_counted_once_when_the_step_transaction_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rollback takes the step's record and flag, so the spawn is recovered, but its dollars stay counted once.

    The lifecycle is left as a committed step would leave it: the engine never writes the lifecycle (its stream
    spend reaches it only through the dashboard's finalize, outside any step transaction), so a rollback takes
    nothing from it, and the counted session's dollars must not be added there either.
    """
    from sqlalchemy.exc import OperationalError

    from sova.core.workflow import WorkflowEngine

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, lifecycle_id = await _seed_linked_engine_run()
    ctx = _make_ctx(tmp_path, task_run_id=run_id)
    engine = WorkflowEngine(steps=[_BilledMeteredStep(name="develop")], ctx=ctx)
    failing = AsyncMock(side_effect=OperationalError("UPDATE", {}, Exception("disk I/O error")))
    with patch.object(engine, "_update_step_execution", failing):
        await engine.run()

    assert ctx.cost_usd == _RECOVERED_COST
    [record] = await _records()
    assert record.cost_usd == _RECOVERED_COST
    async with await get_session() as session:
        assert Decimal((await session.get(TaskRun, run_id)).total_cost_usd) == _RECOVERED_COST
    assert await _lifecycle_total(lifecycle_id) == Decimal("2")


@pytest.mark.usefixtures("priced_codex_model")
async def test_a_billed_spawn_whose_reconcile_failed_is_not_counted_again_by_the_next_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The step transaction rolled back and its reconcile failed: a later attempt's reconcile skips the dollars."""
    from sqlalchemy.exc import OperationalError

    from sova.core.workflow import WorkflowEngine

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    ctx = _make_ctx(tmp_path)
    engine = WorkflowEngine(steps=[_BilledMeteredStep(name="develop")], ctx=ctx)
    failing = AsyncMock(side_effect=OperationalError("UPDATE", {}, Exception("disk I/O error")))
    with (
        patch.object(engine, "_update_step_execution", failing),
        patch("sova.core.workflow.reconcile_codex_spawns_safely", AsyncMock(return_value=None)),
    ):
        await engine.run()
    # The next attempt resets the per-attempt billed set; the run-cumulative one keeps the session.
    ctx.codex_sessions_billed = set()

    await engine._reconcile(ctx.project_dir, engine._task_run_id)

    assert ctx.cost_usd == _RECOVERED_COST
    [record] = await _records()
    assert record.cost_usd == _RECOVERED_COST
    async with await get_session() as session:
        assert Decimal((await session.get(TaskRun, engine._task_run_id)).total_cost_usd) == _RECOVERED_COST


@pytest.mark.usefixtures("priced_codex_model")
async def test_the_cli_run_total_write_flags_the_counted_sessions_it_holds(tmp_path: Path) -> None:
    """``_persist_run_cost()`` writes the total itself, so it must flag the sessions it counted, like write_run_cost."""
    from sova.cli.commands.run import _persist_run_cost

    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, step_id = await _seed_step([_entry(SID, cost_source="estimated")])
    ctx = _make_ctx(tmp_path, task_run_id=run_id)
    ctx.add_cost(_RECOVERED_COST)
    ctx.codex_sessions_counted.add(SID)

    await _persist_run_cost(ctx, run_id)

    [entry] = await _entries(step_id)
    assert entry["counted"] is True
    assert await reconcile_codex_spawns(None, run_id, home=tmp_path) == Reconciled(records=1)
    async with await get_session() as session:
        assert Decimal((await session.get(TaskRun, run_id)).total_cost_usd) == _RECOVERED_COST


@pytest.mark.usefixtures("priced_codex_model")
async def test_a_run_total_holding_a_billed_spawn_flags_it_for_any_later_reconcile(tmp_path: Path) -> None:
    """``--resume`` or a dead-run sweep has no context: the durable ``counted`` flag keeps the dollars out."""
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, step_id = await _seed_step([_entry(SID, cost_source="estimated")])

    async with await get_session() as session, session.begin():
        await codex_recovery.write_run_cost(session, run_id, lambda: _RECOVERED_COST, {SID, "unknown-session"})
    [entry] = await _entries(step_id)
    assert entry["counted"] is True

    reconciled = await reconcile_codex_spawns(None, run_id, home=tmp_path)

    assert reconciled == Reconciled(records=1)
    assert [record.cost_usd for record in await _records()] == [_RECOVERED_COST]
    async with await get_session() as session:
        assert Decimal((await session.get(TaskRun, run_id)).total_cost_usd) == _RECOVERED_COST


@pytest.mark.usefixtures("priced_codex_model")
async def test_recovered_and_finalized_stream_spend_both_reach_the_lifecycle_once(tmp_path: Path) -> None:
    """The lifecycle takes the reconcile's increment and, at finalize, only the stream's own cost: X + Y."""
    from sova.runs.issue_lifecycle import finalize_phase_from_run, link_task_run_to_lifecycle

    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    async with await get_session() as session, session.begin():
        run = TaskRun(issue_number="42", role="developer", status="running")
        session.add(run)
        await session.flush()
        lifecycle_id = await link_task_run_to_lifecycle(session, run)
        session.add(
            StepExecution(
                task_run_id=run.id,
                step_name="develop",
                status="running",
                codex_sessions=[_entry(SID, cost_source="estimated")],
            )
        )
        run_id = run.id
    assert lifecycle_id is not None

    await reconcile_codex_spawns(None, run_id, home=tmp_path)
    async with await get_session() as session, session.begin():
        await finalize_phase_from_run(session, run_id, 0, 0.25)

    assert await _lifecycle_total(lifecycle_id) == _RECOVERED_COST + Decimal("0.25")


async def test_the_total_increments_survive_a_null_total() -> None:
    """A database migrated from before NOT NULL (006 left the lifecycle total nullable) may hold a NULL total:
    NULL + cost stays NULL, so both increments wrap the column in COALESCE."""
    session = AsyncMock()
    task_run = TaskRun(id=1, lifecycle_id=2)

    await codex_recovery._add_to_run_totals(session, task_run, Decimal("0.5"))

    statements = [str(call.args[0]).lower() for call in session.execute.call_args_list]
    assert len(statements) == 2
    assert all("coalesce(" in statement for statement in statements)


@pytest.mark.usefixtures("priced_codex_model")
async def test_a_finished_step_adds_the_recovered_cost_to_the_lifecycle_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine writes the run total from ctx and never touches the lifecycle, so the reconcile's increment is
    the only one the recovered dollars get there."""
    from sova.core.workflow import WorkflowEngine
    from sova.db.models import IssueLifecycle

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    async with await get_session() as session, session.begin():
        lifecycle = IssueLifecycle(issue_number="42", total_cost_usd=Decimal("2"))
        session.add(lifecycle)
        await session.flush()
        run = TaskRun(issue_number="42", role="developer", status="running", lifecycle_id=lifecycle.id)
        session.add(run)
        await session.flush()
        run_id, lifecycle_id = run.id, lifecycle.id
    ctx = _make_ctx(tmp_path, task_run_id=run_id)
    await WorkflowEngine(steps=[_MeteredSpawningStep(name="develop")], ctx=ctx).run()

    async with await get_session() as session:
        assert Decimal((await session.get(TaskRun, run_id)).total_cost_usd) == _RECOVERED_COST
        assert (
            Decimal((await session.get(IssueLifecycle, lifecycle_id)).total_cost_usd) == Decimal("2") + _RECOVERED_COST
        )


@pytest.mark.usefixtures("priced_codex_model")
async def test_a_sigterm_shutdown_keeps_the_recovered_cost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sova.cli.commands.run import _handle_sigterm_shutdown

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, _step_id = await _seed_step([_entry(SID, cost_source="estimated")])
    ctx = _make_ctx(tmp_path)
    ctx.project_dir = None
    ctx.cost_usd = Decimal("1")

    await _handle_sigterm_shutdown(ctx, run_id)

    assert ctx.cost_usd == Decimal("1") + _RECOVERED_COST
    async with await get_session() as session:
        assert Decimal((await session.get(TaskRun, run_id)).total_cost_usd) == Decimal("1") + _RECOVERED_COST


@pytest.mark.usefixtures("priced_codex_model")
async def test_a_resume_starts_from_a_cost_that_includes_the_recovered_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sova.cli.commands.run import _run_workflow
    from sova.config.models import ProjectConfig

    class _Dispatched(Exception):
        pass

    started_from: list[Decimal] = []

    async def _dispatch(ctx, *args: object, **kwargs: object) -> None:  # noqa: ANN001 (test double)
        started_from.append(ctx.cost_usd)
        raise _Dispatched

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    _write_rollout(tmp_path, SID, _FULL_ROLLOUT)
    run_id, _step_id = await _seed_step([_entry(SID, cost_source="estimated")])
    async with await get_session() as session, session.begin():
        run = await session.get(TaskRun, run_id)
        run.status = "interrupted"
        run.total_cost_usd = Decimal("1")
    with (
        patch("sova.cli.commands.run.load_config", return_value=ProjectConfig(github_repo="o/r")),
        patch("sova.adapters.create_adapter", return_value=AsyncMock()),
        patch("sova.db.session.init_db", new=AsyncMock()),
        patch("sova.utils.logging.setup_logging"),
        patch("sova.roles.dispatcher.dispatch", new=_dispatch),
        pytest.raises(_Dispatched),
    ):
        await _run_workflow("1395", project_dir=tmp_path, role_name=None, force=False, resume_run_id=run_id)

    assert started_from == [Decimal("1") + _RECOVERED_COST]
