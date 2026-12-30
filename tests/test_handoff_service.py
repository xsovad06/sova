"""Tests for sova.runs.handoff_store: unreadable handoff surfacing."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sova.ipc import handoff as ipc_handoff
from sova.ipc.handoff import UnreadableHandoffError
from sova.runs import handoff_store, hooks
from sova.runs.handoff_store import ActionOutcome
from sova.utils.dedup_log import warn_key


def _control_dir(project_dir: Path) -> Path:
    d = project_dir / ".claude" / "agent-control"
    d.mkdir(parents=True, exist_ok=True)
    return d


class TestGetAllHandoffs:
    def test_non_object_json_is_logged_with_its_path(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        odd = control / "handoff-3.json"
        odd.write_text("[]", encoding="utf-8")

        with patch.object(ipc_handoff, "log") as mock_log:
            assert handoff_store.read_handoff_json(odd) is None

        assert mock_log.warning.call_count == 1
        assert mock_log.warning.call_args.kwargs["path"] == str(odd)
        assert "list" in mock_log.warning.call_args.kwargs["reason"]


class TestSchemaInvalidReporting:
    def test_a_schema_valid_handoff_is_not_reported(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        good = ipc_handoff.DashboardHandoff(source="developer", status="completed", issue="21", summary="done")
        ipc_handoff.write_handoff_file(tmp_path, good)
        assert (control / "handoff-21.json").exists()

        schema_invalid: list[str] = []
        results = handoff_store.get_all_handoffs(tmp_path, schema_invalid_out=schema_invalid)

        assert [h["issue"] for h in results] == ["21"]
        assert schema_invalid == []


class TestUnreadableWarningCarriesNoFileContent:
    """A traceback frame holds the file text and a validation error holds its input, so neither is logged."""

    SECRET = "ghp_supersecrettoken1234567890"

    def test_a_validation_failure_names_the_field_but_not_the_value(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        bad = control / "handoff-25.json"
        bad.write_text(
            '{"source": "developer", "status": "' + self.SECRET + '", "summary": "s"}',
            encoding="utf-8",
        )

        with patch.object(ipc_handoff, "log") as mock_log:
            ipc_handoff.read_all_handoff_files(tmp_path)

        kwargs = mock_log.warning.call_args.kwargs
        assert "exc_info" not in kwargs
        assert kwargs["error"].startswith("ValidationError: status")
        assert self.SECRET not in kwargs["error"]
        assert len(kwargs["error"]) <= 200


class TestNewestHandoffRace:
    def test_every_candidate_cleared_reads_as_no_handoff(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        racing = control / "handoff-28.json"
        racing.write_text("{}", encoding="utf-8")
        real_glob = Path.glob

        def glob_then_clear(self: Path, pattern: str):
            found = list(real_glob(self, pattern))
            racing.unlink(missing_ok=True)
            return iter(found)

        with patch.object(Path, "glob", glob_then_clear):
            assert ipc_handoff.read_handoff_file(tmp_path) is None


class TestStaleTempFileSweep:
    def test_archive_removes_a_temp_file_left_by_a_killed_write(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        leftover = control / ".handoff-20.json.deadbeef.tmp"
        leftover.write_text("{", encoding="utf-8")
        old = leftover.stat().st_mtime - 3600
        os.utime(leftover, (old, old))
        inflight = control / ".handoff-21.json.cafe.tmp"
        inflight.write_text("{", encoding="utf-8")

        handoff_store.archive_all_handoffs(tmp_path)

        assert not leftover.exists()
        assert inflight.exists(), "a write that is happening right now must not be swept"


class TestUnreadableHandoffIsPreserved:
    """The clear functions delete the files they archive, so an unreadable file is copied first."""

    def test_clear_all_archives_a_non_utf8_handoff_before_deleting_it(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        raw = b'{"issue": "5", "note": "caf\xe9"}'
        (control / "handoff-5.json").write_bytes(raw)

        assert handoff_store.clear_all_handoffs(tmp_path) is True

        assert not (control / "handoff-5.json").exists()
        archived = list((control / "handoff-archive").glob("*.json"))
        assert len(archived) == 1
        assert "unreadable" in archived[0].name
        assert archived[0].read_bytes() == raw

    def test_readable_handoff_keeps_its_source_in_the_archive_name(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        (control / "handoff-7.json").write_text('{"issue": "7", "source": "reviewer"}', encoding="utf-8")

        handoff_store.archive_all_handoffs(tmp_path)

        assert [p.name.split("_", 1)[1] for p in (control / "handoff-archive").glob("*.json")] == [
            "reviewer_7_handoff-7.json"
        ]


class TestReadHandoffFileEdges:
    def test_a_recovered_file_clears_its_warned_version(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        hf = control / "handoff-8.json"
        hf.write_text("{not json", encoding="utf-8")
        assert handoff_store.read_handoff_json(hf) is None
        assert warn_key(hf) in ipc_handoff._warned_unreadable

        hf.write_text('{"issue": "8"}', encoding="utf-8")

        assert handoff_store.read_handoff_json(hf) == {"issue": "8"}
        assert warn_key(hf) not in ipc_handoff._warned_unreadable


class TestWarnedUnreadablePruning:
    def test_scan_drops_entries_for_files_that_no_longer_exist(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        gone = control / "handoff-10.json"
        kept = control / "handoff-11.json"
        gone.write_text("{not json", encoding="utf-8")
        kept.write_text("{not json", encoding="utf-8")
        assert handoff_store.get_all_handoffs(tmp_path) == []
        assert {warn_key(gone), warn_key(kept)} <= set(ipc_handoff._warned_unreadable)

        gone.unlink()
        handoff_store.get_all_handoffs(tmp_path)

        assert warn_key(gone) not in ipc_handoff._warned_unreadable
        assert warn_key(kept) in ipc_handoff._warned_unreadable

    def test_scan_of_a_missing_control_dir_drops_its_entries(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        hf = control / "handoff-12.json"
        hf.write_text("{not json", encoding="utf-8")
        handoff_store.get_all_handoffs(tmp_path)
        assert warn_key(hf) in ipc_handoff._warned_unreadable

        hf.unlink()
        control.rmdir()
        handoff_store.get_all_handoffs(tmp_path)

        assert warn_key(hf) not in ipc_handoff._warned_unreadable


class TestReadCachedPathEdges:
    def test_stat_failure_reads_as_no_handoff(self) -> None:
        hf = MagicMock(spec=Path)
        hf.exists.return_value = True
        hf.stat.side_effect = OSError("stale file handle")

        assert handoff_store._read_cached_path(hf, "stat-failure-key") is None

    def test_unchanged_file_is_served_from_cache(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        hf = control / "handoff-6.json"
        hf.write_text('{"issue": "6"}', encoding="utf-8")
        ck = "cache-hit-key"

        with patch.object(handoff_store, "read_handoff_json", wraps=handoff_store.read_handoff_json) as spy:
            first = handoff_store._read_cached_path(hf, ck)
            second = handoff_store._read_cached_path(hf, ck)

        assert first == second == {"issue": "6"}
        spy.assert_called_once()


def _write(control: Path, name: str, **data: object) -> Path:
    import json

    path = control / name
    path.write_text(json.dumps({"source": "developer", "status": "awaiting_action", **data}), encoding="utf-8")
    return path


class TestClearHandoffNeedsAKey:
    """An empty key clears nothing; only clear_all_handoffs() clears everything (issue #1569)."""

    @pytest.mark.parametrize("issue", ["", None, "   ", "#", " # "])
    def test_an_empty_key_clears_and_archives_nothing(self, tmp_path: Path, issue: str | None) -> None:
        control = _control_dir(tmp_path)
        files = [_write(control, "handoff-1.json", issue="1"), _write(control, "handoff.json", pr_number=7)]

        assert handoff_store.clear_handoff(tmp_path, issue=issue) is False

        assert all(f.exists() for f in files)
        assert not (control / "handoff-archive").exists()

    def test_a_legacy_file_naming_the_issue_is_cleared_by_that_key(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        legacy = _write(control, "handoff.json", issue="#9")
        other = _write(control, "handoff-1.json", issue="1")

        assert handoff_store.clear_handoff(tmp_path, issue="9") is True

        assert not legacy.exists()
        assert other.exists()

    def test_clear_all_removes_every_file_and_resets_every_cache_entry(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        _write(control, "handoff-1.json", issue="1")
        _write(control, "handoff.json", pr_number=7)
        assert handoff_store.get_handoff(tmp_path, issue="1") is not None

        before = (control / "handoff-1.json").stat()

        assert handoff_store.clear_all_handoffs(tmp_path) is True

        assert handoff_store.get_all_handoffs(tmp_path) == []
        # A rewrite carrying the very same mtime must still be read fresh, not answered from the cache.
        rewritten = _write(control, "handoff-1.json", issue="1", summary="rewritten")
        os.utime(rewritten, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert handoff_store.get_handoff(tmp_path, issue="1")["summary"] == "rewritten"


class TestArchiveHandoffNeedsAKey:
    @pytest.mark.parametrize("issue", ["", None, "   ", "#"])
    def test_an_empty_key_archives_nothing(self, tmp_path: Path, issue: str | None) -> None:
        control = _control_dir(tmp_path)
        _write(control, "handoff-1.json", issue="1")
        _write(control, "handoff.json", pr_number=7)

        assert handoff_store.archive_handoff(tmp_path, issue=issue) is None
        assert not (control / "handoff-archive").exists()

    def test_an_issue_archives_only_its_own_file(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        _write(control, "handoff-1.json", issue="1")
        _write(control, "handoff-2.json", issue="2")

        assert handoff_store.archive_handoff(tmp_path, issue="#1")["issue"] == "1"
        assert len(list((control / "handoff-archive").glob("*.json"))) == 1


class TestPrHandoffs:
    def test_an_issue_and_a_pr_together_are_refused(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        files = [_write(control, "handoff-1.json", issue="1"), _write(control, "handoff-pr-7.json", pr_number=7)]

        with pytest.raises(ValueError, match="not both"):
            handoff_store.clear_handoff(tmp_path, issue="1", pr_number=7)
        with pytest.raises(ValueError, match="not both"):
            handoff_store.get_target_handoffs(tmp_path, issue="1", pr_number=7)

        assert all(f.exists() for f in files)

    @pytest.mark.parametrize("content", ["{not json", "[]"])
    def test_an_unreadable_file_of_the_pr_is_reported_and_kept(self, tmp_path: Path, content: str) -> None:
        hf = _control_dir(tmp_path) / "handoff-pr-7.json"
        hf.write_text(content, encoding="utf-8")

        with pytest.raises(UnreadableHandoffError, match="handoff-pr-7.json"):
            handoff_store.get_target_handoffs(tmp_path, pr_number=7)
        with pytest.raises(UnreadableHandoffError, match="handoff-pr-7.json"):
            handoff_store.clear_handoff(tmp_path, pr_number=7)
        assert hf.exists()

    @pytest.mark.parametrize("content", ['{"issue": "pr-7", "pr_number": 7}', '{"pr_number": 8}'])
    def test_a_file_is_matched_by_what_it_holds_not_by_its_name(self, tmp_path: Path, content: str) -> None:
        hf = _control_dir(tmp_path) / "handoff-pr-7.json"
        hf.write_text(content, encoding="utf-8")

        assert handoff_store.get_target_handoffs(tmp_path, pr_number=7) == []
        assert handoff_store.clear_handoff(tmp_path, pr_number=7) is False
        assert hf.exists()

    @pytest.mark.parametrize("as_read", [False, True])
    @pytest.mark.parametrize(
        ("own", "held", "target"),
        [
            ("handoff-pr-7.json", {"pr_number": "7"}, {"pr_number": 7}),
            ("handoff-42.json", {"issue": "#42", "pr_number": 7}, {"issue": "42"}),
        ],
    )
    def test_both_files_of_a_target_are_read_and_cleared(
        self, tmp_path: Path, own: str, held: dict, target: dict, as_read: bool
    ) -> None:
        control = _control_dir(tmp_path)
        _write(control, own, summary="own", **held)
        _write(control, "handoff.json", summary="legacy", **held)

        read = handoff_store.get_target_handoffs(tmp_path, **target)
        assert [h["summary"] for h in read] == ["own", "legacy"]
        assert handoff_store.clear_handoff(tmp_path, **target, expected=read if as_read else None) is True

        assert handoff_store.get_all_handoffs(tmp_path) == []
        assert len(list((control / "handoff-archive").glob("*.json"))) == 2

    def test_a_file_rewritten_since_the_read_stays_while_the_other_is_cleared(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        own = _write(control, "handoff-pr-7.json", pr_number=7, summary="own")
        legacy = _write(control, "handoff.json", pr_number=7, summary="legacy")
        read = handoff_store.get_target_handoffs(tmp_path, pr_number=7)
        _write(control, "handoff.json", pr_number=7, summary="rewritten")

        assert handoff_store.clear_handoff(tmp_path, pr_number=7, expected=read) is True
        assert (own.exists(), legacy.exists()) == (False, True)
        assert [h["summary"] for h in handoff_store.get_target_handoffs(tmp_path, pr_number=7)] == ["rewritten"]

    @pytest.mark.parametrize("issue", ["", None, "#"])
    def test_no_target_reads_nothing(self, tmp_path: Path, issue: str | None) -> None:
        _write(_control_dir(tmp_path), "handoff.json", pr_number=7)
        assert handoff_store.get_target_handoffs(tmp_path, issue=issue) == []


class TestClearIssuelessHandoff:
    def test_clears_only_the_pr_only_file(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        legacy = _write(control, "handoff.json", pr_number=7)
        _write(control, "handoff-1.json", issue="1")
        _write(control, "handoff-2.json", issue="2")

        assert handoff_store.clear_issueless_handoff(tmp_path) is True

        assert not legacy.exists()
        assert sorted(h["issue"] for h in handoff_store.get_all_handoffs(tmp_path)) == ["1", "2"]
        assert len(list((control / "handoff-archive").glob("*.json"))) == 1


_AGENT_ACTION = {"id": "go", "label": "Go", "mode": "agent", "args": {"issue": "", "pr": 7, "role": "reviewer"}}


class TestExecuteAction:
    """execute_action() clears the handoff only after its start succeeded (issue #1569)."""

    @pytest.fixture(autouse=True)
    def snapshot_invalidate(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MagicMock:
        from unittest.mock import AsyncMock

        monkeypatch.setattr(handoff_store, "current_project_dir", lambda: tmp_path)
        monkeypatch.setattr(handoff_store, "get_synthesized_handoff", AsyncMock(return_value=None))
        handoff_store._handoff_caches.clear()
        snapshot = MagicMock()
        monkeypatch.setattr(hooks, "handoff_changed", snapshot)
        return snapshot

    async def test_a_pr_only_handoff_clears_its_own_file_and_leaves_two_others_pending(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        control = _control_dir(tmp_path)
        legacy = _write(control, "handoff.json", pr_number=7, next_actions=[_AGENT_ACTION])
        _write(control, "handoff-1.json", issue="1", next_actions=[_AGENT_ACTION])
        _write(control, "handoff-2.json", issue="2", next_actions=[_AGENT_ACTION])

        with patch.object(agent_lifecycle, "start_agent", AsyncMock(return_value={"status": "started"})) as start:
            result = await handoff_store.execute_action("go", "pr:7")

        # start_agent() would clear before its spawn, which can still fail; execute_action() clears after it.
        assert start.await_args.kwargs["_skip_handoff_clear"] is True
        assert result.outcome is ActionOutcome.STARTED
        assert result.payload["action"] == "Go"
        assert not legacy.exists()
        assert sorted(h["issue"] for h in handoff_store.get_all_handoffs()) == ["1", "2"]

    @pytest.mark.parametrize(
        ("own", "held", "ref"),
        [("handoff-pr-7.json", {"pr_number": 7}, "pr:7"), ("handoff-42.json", {"issue": "42", "pr_number": 7}, "42")],
    )
    @pytest.mark.parametrize("rewritten", [False, True])
    async def test_a_started_action_clears_both_files_as_they_were_before_the_start(
        self, tmp_path: Path, own: str, held: dict, ref: str, rewritten: bool
    ) -> None:
        from sova.runs import lifecycle as agent_lifecycle

        control = _control_dir(tmp_path)
        _write(control, own, summary="own", next_actions=[_AGENT_ACTION], **held)
        _write(control, "handoff.json", summary="legacy", next_actions=[_AGENT_ACTION], **held)
        _write(control, "handoff-1.json", issue="1", summary="other", next_actions=[_AGENT_ACTION])

        async def start(*_args: object, **_kwargs: object) -> dict:
            if rewritten:
                _write(control, "handoff.json", summary="newer", **held)
            return {"status": "started"}

        with patch.object(agent_lifecycle, "start_agent", start):
            result = await handoff_store.execute_action("go", ref)

        assert result.outcome is ActionOutcome.STARTED
        pending = {h["summary"] for h in handoff_store.get_all_handoffs()}
        assert pending == ({"other", "newer"} if rewritten else {"other"})

    @pytest.mark.parametrize(
        "refusal",
        [
            {"error": "busy", "code": "no_free_slot"},
            {"status": "error", "code": "issue_conflict", "detail": "busy"},
        ],
    )
    async def test_a_refused_start_leaves_the_handoff_pending_and_a_retry_clears_it(
        self, tmp_path: Path, snapshot_invalidate: MagicMock, refusal: dict
    ) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        hf = _write(_control_dir(tmp_path), "handoff-1.json", issue="1", next_actions=[_AGENT_ACTION])
        start = AsyncMock(side_effect=[refusal, {"status": "started"}])

        with patch.object(agent_lifecycle, "start_agent", start):
            refused = await handoff_store.execute_action("go", "1")
            assert (refused.outcome, refused.detail) == (ActionOutcome.REFUSED, "busy")
            assert hf.exists()
            snapshot_invalidate.assert_not_called()

            retried = await handoff_store.execute_action("go", "1")

        assert retried.outcome is ActionOutcome.STARTED
        assert not hf.exists()
        snapshot_invalidate.assert_called_once()

    @pytest.mark.parametrize(
        ("start_result", "invalidated"), [({"status": "started"}, True), ({"error": "conflict"}, False)]
    )
    async def test_a_synthesized_handoff_drops_its_cache_only_after_a_start(
        self, monkeypatch: pytest.MonkeyPatch, start_result: dict, invalidated: bool
    ) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        synthesized = {"source": "pr-review-state", "issue": "4", "pr_number": 9, "next_actions": [_AGENT_ACTION]}
        monkeypatch.setattr(handoff_store, "get_synthesized_handoff", AsyncMock(return_value=synthesized))
        invalidate = MagicMock()
        monkeypatch.setattr(handoff_store, "invalidate_synthesis_cache", invalidate)
        clear = MagicMock()
        monkeypatch.setattr(handoff_store, "clear_handoff", clear)

        with patch.object(agent_lifecycle, "start_agent", AsyncMock(return_value=start_result)):
            await handoff_store.execute_action("go", "4")

        assert invalidate.called is invalidated
        clear.assert_not_called()

    async def test_an_unsupported_mode_starts_nothing_and_keeps_the_handoff(self, tmp_path: Path) -> None:
        hf = _write(_control_dir(tmp_path), "handoff-1.json", issue="1", next_actions=[{"id": "sh", "mode": "shell"}])

        result = await handoff_store.execute_action("sh", "1")

        assert result.outcome is ActionOutcome.UNSUPPORTED
        assert hf.exists()

    async def test_a_started_action_leaves_another_prs_handoff_of_the_same_issue(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        control = _control_dir(tmp_path)
        own = _write(control, "handoff-42.json", issue="42", pr_number=7, next_actions=[_AGENT_ACTION])
        other = _write(control, "handoff.json", issue="42", pr_number=8, next_actions=[_AGENT_ACTION])

        with patch.object(agent_lifecycle, "start_agent", AsyncMock(return_value={"status": "started"})):
            await handoff_store.execute_action("go", "42")

        assert (own.exists(), other.exists()) == (False, True)

    async def test_an_action_keeps_the_targets_other_file_that_does_not_offer_it(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        control = _control_dir(tmp_path)
        own = _write(control, "handoff-pr-7.json", pr_number=7, next_actions=[_AGENT_ACTION])
        newer = _write(control, "handoff.json", pr_number=7, next_actions=[{**_AGENT_ACTION, "id": "x", "label": "X"}])

        with patch.object(agent_lifecycle, "start_agent", AsyncMock(return_value={"status": "started"})):
            await handoff_store.execute_action("go", "pr:7")

        assert (own.exists(), newer.exists()) == (False, True)

    async def test_an_action_of_a_prs_own_file_clears_that_file(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        control = _control_dir(tmp_path)
        own = _write(control, "handoff-pr-7.json", pr_number=7, next_actions=[_AGENT_ACTION])
        other = _write(control, "handoff.json", pr_number=8, next_actions=[_AGENT_ACTION])

        with patch.object(agent_lifecycle, "start_agent", AsyncMock(return_value={"status": "started"})):
            await handoff_store.execute_action("go", "pr:7")

        assert (own.exists(), other.exists()) == (False, True)

    async def test_an_action_of_a_handoff_that_names_no_target_clears_only_the_legacy_file(
        self, tmp_path: Path
    ) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        control = _control_dir(tmp_path)
        legacy = _write(control, "handoff.json", next_actions=[_AGENT_ACTION])
        others = [_write(control, "handoff-1.json", issue="1"), _write(control, "handoff-pr-7.json", pr_number=7)]

        with patch.object(agent_lifecycle, "start_agent", AsyncMock(return_value={"status": "started"})):
            result = await handoff_store.execute_action("go")

        assert result.outcome is ActionOutcome.STARTED
        assert not legacy.exists()
        assert all(f.exists() for f in others)

    async def test_concurrent_requests_for_one_handoff_start_it_once(self, tmp_path: Path) -> None:
        """The handoff stays listed during the start, so a second request must be refused, not started again."""
        import asyncio
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        hf = _write(_control_dir(tmp_path), "handoff-1.json", issue="1", next_actions=[_AGENT_ACTION])
        release = asyncio.Event()

        async def _slow_start(*_args: object, **_kwargs: object) -> dict:
            await release.wait()
            return {"status": "started"}

        start = AsyncMock(side_effect=_slow_start)
        with patch.object(agent_lifecycle, "start_agent", start):
            first = asyncio.create_task(handoff_store.execute_action("go", "1"))
            await asyncio.sleep(0)
            second = await handoff_store.execute_action("go", "1")
            release.set()
            first_result = await first

        start.assert_awaited_once()
        assert second.outcome is ActionOutcome.REFUSED
        assert first_result.outcome is ActionOutcome.STARTED
        assert not hf.exists()

    async def test_a_command_action_starts_without_clearing_first(self, tmp_path: Path) -> None:
        from unittest.mock import AsyncMock

        from sova.runs import lifecycle as agent_lifecycle

        action = {"id": "merge", "label": "Merge", "mode": "claude-command", "command": "integrate-pr", "args": {}}
        hf = _write(_control_dir(tmp_path), "handoff-1.json", issue="1", next_actions=[action])

        with patch.object(agent_lifecycle, "start_command", AsyncMock(return_value={"status": "started"})) as start:
            result = await handoff_store.execute_action("merge", "1")

        assert start.await_args.kwargs["_skip_handoff_clear"] is True
        assert result.outcome is ActionOutcome.STARTED
        assert not hf.exists()

    async def test_an_unknown_mode_is_unsupported(self, tmp_path: Path) -> None:
        hf = _write(_control_dir(tmp_path), "handoff-1.json", issue="1", next_actions=[{"id": "x", "mode": "teleport"}])

        result = await handoff_store.execute_action("x", "1")

        assert result.outcome is ActionOutcome.UNSUPPORTED
        assert result.detail == "Unknown execution type: unknown"
        assert hf.exists()

    @pytest.mark.parametrize("ref", ["pr:", "pr:abc", "pr:٣"])
    async def test_a_malformed_pr_ref_matches_nothing(self, tmp_path: Path, ref: str) -> None:
        _write(_control_dir(tmp_path), "handoff.json", pr_number=7, next_actions=[_AGENT_ACTION])

        result = await handoff_store.execute_action("go", ref)

        assert result.outcome is ActionOutcome.NOT_FOUND

    async def test_a_failed_clear_after_a_start_is_logged_not_raised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, snapshot_invalidate: MagicMock
    ) -> None:
        from unittest.mock import AsyncMock

        from structlog.testing import capture_logs

        from sova.runs import lifecycle as agent_lifecycle

        _write(_control_dir(tmp_path), "handoff-1.json", issue="1", next_actions=[_AGENT_ACTION])
        monkeypatch.setattr(handoff_store, "clear_handoff", MagicMock(side_effect=OSError("read-only")))

        with (
            patch.object(agent_lifecycle, "start_agent", AsyncMock(return_value={"status": "started"})),
            capture_logs() as logs,
        ):
            result = await handoff_store.execute_action("go", "1")

        assert result.outcome is ActionOutcome.STARTED
        assert any(e["event"] == "handoff.clear_after_start_failed" for e in logs)
        snapshot_invalidate.assert_called_once()


class TestArchivePruning:
    def test_the_archive_keeps_only_the_newest_fifty(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        archive = control / "handoff-archive"
        archive.mkdir()
        old = [archive / f"20260101-0000{i:02d}_old.json" for i in range(55)]
        for i, path in enumerate(old):
            path.write_text("{}", encoding="utf-8")
            # Distinct mtimes in name order, so the result does not depend on how ties would sort.
            os.utime(path, (1_767_225_600 + i, 1_767_225_600 + i))
        _write(control, "handoff-1.json", issue="1")

        handoff_store.clear_handoff(tmp_path, issue="1")

        kept = {p.name for p in archive.glob("*.json")}
        assert len(kept) == 50
        assert kept.isdisjoint(p.name for p in old[:6])
        assert {p.name for p in old[6:]} <= kept
        assert len([n for n in kept if not n.endswith("_old.json")]) == 1


class TestReadOwnedHandoff:
    """read_owned_handoff() never hands an issue-less run another issue's handoff (issue #1569)."""

    def test_an_issue_read_falls_back_to_a_legacy_file_naming_it(self, tmp_path: Path) -> None:
        control = _control_dir(tmp_path)
        _write(control, "handoff.json", issue="9", summary="legacy")

        owned = ipc_handoff.read_owned_handoff(tmp_path, "9")
        assert owned is not None
        assert owned[0].summary == "legacy"
        assert ipc_handoff.read_owned_handoff(tmp_path, "8") is None
