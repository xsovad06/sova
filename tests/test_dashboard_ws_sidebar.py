"""The /ws/agents/status socket carries the feed, activity and handoff the sidebar used to poll (issue #1459)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sova.dashboard.routers import agents as agents_router
from sova.dashboard.routers.agents import _ConnectionManager
from sova.work.feed import FeedEventSeverity, FeedService


@pytest.fixture(autouse=True)
def _no_real_work_items_build():
    """The producer rebuilds the work-items snapshot on its first tick: keep these tests off the tracker."""
    with patch.object(agents_router, "_refresh_work_items_snapshot", AsyncMock()) as refresh:
        yield refresh


def _socket() -> MagicMock:
    ws = MagicMock()
    ws.send_json = AsyncMock()
    return ws


def _sent_types(ws: MagicMock) -> list[str]:
    return [call.args[0]["type"] for call in ws.send_json.await_args_list]


class TestPushChanged:
    async def test_a_changed_message_is_sent_again(self) -> None:
        mgr = _ConnectionManager()
        ws = _socket()
        mgr._groups[None] = [ws]
        build = AsyncMock(side_effect=[{"type": "activity", "data": 1}, {"type": "activity", "data": 2}])
        last_sent: dict[str, str] = {}

        await mgr._push_changed(None, "activity", build, last_sent)
        await mgr._push_changed(None, "activity", build, last_sent)

        assert [c.args[0]["data"] for c in ws.send_json.await_args_list] == [1, 2]


class TestFeedForwarding:
    async def test_a_feed_event_reaches_the_socket_and_the_subscription_is_released(self) -> None:
        feed = FeedService()
        # History persistence is not under test: publish at once, as without an event loop.
        feed._schedule_persist = MagicMock(return_value=False)  # type: ignore[method-assign]
        mgr = _ConnectionManager()
        ws = _socket()
        mgr._groups[None] = [ws]
        with patch.object(agents_router, "get_feed_service", return_value=feed):
            task = asyncio.create_task(mgr._feed_loop(None))
            await asyncio.sleep(0)
            feed.emit("PR merged", severity=FeedEventSeverity.info)
            for _ in range(20):
                if ws.send_json.await_count:
                    break
                await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        message = ws.send_json.await_args_list[0].args[0]
        assert message["type"] == "feed"
        assert message["event"]["title"] == "PR merged"
        assert feed._subscribers == {}


class TestProducerLoop:
    async def test_activity_and_handoff_are_pushed_on_the_first_tick_and_not_repeated_while_unchanged(self) -> None:
        mgr = _ConnectionManager()
        ws = _socket()
        mgr._groups[None] = [ws]
        ticks = 0
        real_sleep = asyncio.sleep

        async def fake_sleep(_seconds: float) -> None:
            nonlocal ticks
            ticks += 1
            for _ in range(5):  # let the handoff push, which runs beside the tick, finish its broadcast
                await real_sleep(0)
            if ticks >= 2:
                mgr._groups.clear()

        with (
            patch("sova.runs.status.get_all_agent_statuses", AsyncMock(return_value=[])),
            patch.object(agents_router, "_build_activity_message", AsyncMock(return_value={"type": "activity"})),
            patch.object(agents_router, "_build_handoff_message", AsyncMock(return_value={"type": "handoff"})),
            patch.object(agents_router.asyncio, "sleep", fake_sleep),
        ):
            await mgr._produce_loop(None)

        assert sorted(_sent_types(ws)) == ["activity", "handoff", "status_update", "status_update"]

    async def test_the_producer_runs_in_the_project_context_of_its_socket_slug(self, tmp_path: Path) -> None:
        from sova.config.context import get_project_slug

        mgr = _ConnectionManager()
        mgr._groups[tmp_path] = [_socket()]
        mgr._slugs[tmp_path] = "demo"
        seen: list[str | None] = []

        async def build() -> dict:
            seen.append(get_project_slug())
            mgr._groups.clear()
            return {"type": "activity"}

        with (
            patch("sova.runs.status.get_all_agent_statuses", AsyncMock(return_value=[])),
            patch.object(agents_router, "_build_activity_message", build),
            patch.object(agents_router, "_build_handoff_message", AsyncMock(return_value={"type": "handoff"})),
            patch.object(agents_router.asyncio, "sleep", AsyncMock()),
        ):
            await mgr._produce_loop(tmp_path)

        assert seen == ["demo"]


class TestConnectionLifecycle:
    @pytest.mark.parametrize("slug", [None, "demo"])
    async def test_connect_starts_both_tasks_and_cancel_all_stops_them(self, slug: str | None) -> None:
        mgr = _ConnectionManager()
        ws = _socket()
        with (
            patch("sova.runs.status.get_all_agent_statuses", AsyncMock(return_value=[])),
            patch.object(agents_router, "_build_activity_message", AsyncMock(return_value={"type": "activity"})),
            patch.object(agents_router, "_build_handoff_message", AsyncMock(return_value={"type": "handoff"})),
        ):
            mgr.connect(ws, None, slug)
            assert mgr._slugs[None] == slug
            assert len(mgr._producer_tasks) == 1 and len(mgr._feed_tasks) == 1
            await mgr.cancel_all()

        assert not mgr._producer_tasks and not mgr._feed_tasks and not mgr._slugs


class TestFeedLoopGuard:
    async def test_one_event_that_fails_to_forward_does_not_end_the_forwarder(self) -> None:
        feed = FeedService()
        # History persistence is not under test: publish at once, as without an event loop.
        feed._schedule_persist = MagicMock(return_value=False)  # type: ignore[method-assign]
        mgr = _ConnectionManager()
        ws = _socket()
        mgr._groups[None] = [ws]
        with patch.object(agents_router, "get_feed_service", return_value=feed):
            task = asyncio.create_task(mgr._feed_loop(None))
            await asyncio.sleep(0)
            real_broadcast = mgr._broadcast
            calls = 0

            async def flaky_broadcast(data: dict, project_dir: Path | None) -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise RuntimeError("to_dict blew up")
                await real_broadcast(data, project_dir)

            mgr._broadcast = flaky_broadcast  # type: ignore[method-assign]
            feed.emit("first", severity=FeedEventSeverity.info)
            feed.emit("second", severity=FeedEventSeverity.info)
            for _ in range(40):
                if ws.send_json.await_count:
                    break
                await asyncio.sleep(0.01)
            alive = not task.done()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        assert alive
        assert [c.args[0]["event"]["title"] for c in ws.send_json.await_args_list] == ["second"]


class TestDrainingProducers:
    async def test_cancel_all_cancels_a_producer_that_is_in_its_cleanup_await(self) -> None:
        mgr = _ConnectionManager()
        mgr._groups[None] = [_socket()]
        in_cleanup = asyncio.Event()
        release = asyncio.Event()
        real_sleep = asyncio.sleep

        async def slow_to_cancel_handoff() -> dict:
            in_cleanup.set()
            # A build that is slow to honour its cancel (cleanup of its own), so the producer's cleanup await hangs.
            while not release.is_set():
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    continue
            return {"type": "handoff"}

        async def fake_sleep(_seconds: float) -> None:
            # The last socket leaves: the loop ends and the producer enters its cleanup.
            mgr._groups.clear()
            await real_sleep(0)

        with (
            patch("sova.runs.status.get_all_agent_statuses", AsyncMock(return_value=[])),
            patch.object(agents_router, "_build_activity_message", AsyncMock(return_value={"type": "activity"})),
            patch.object(agents_router, "_build_handoff_message", slow_to_cancel_handoff),
            patch.object(agents_router.asyncio, "sleep", fake_sleep),
        ):
            producer = asyncio.create_task(mgr._produce_loop(None))
            mgr._producer_tasks[None] = producer
            await asyncio.wait_for(in_cleanup.wait(), timeout=5)
            for _ in range(50):
                if producer in mgr._draining:
                    break
                await real_sleep(0.01)
            still_cleaning_up = not producer.done()
            out_of_the_slots = producer not in mgr._producer_tasks.values()
            tracked = producer in mgr._draining
            shutdown = asyncio.create_task(mgr.cancel_all())
            await real_sleep(0.01)
            release.set()  # the slow build finishes, so the producer's cleanup can end
            await asyncio.wait_for(shutdown, timeout=5)

        assert still_cleaning_up and out_of_the_slots and tracked
        # cancel_all() reached the producer through the draining set: it ended cancelled, not by finishing normally.
        assert producer.cancelled()
        assert not mgr._draining


class TestWorkItemsSnapshotWiring:
    async def test_the_producer_refreshes_the_work_items_snapshot_on_its_first_tick_and_every_30th(
        self, _no_real_work_items_build: AsyncMock
    ) -> None:
        mgr = _ConnectionManager()
        mgr._groups[None] = [_socket()]
        ticks = 0
        real_sleep = asyncio.sleep

        async def fake_sleep(_seconds: float) -> None:
            nonlocal ticks
            ticks += 1
            await real_sleep(0)
            if ticks >= 61:
                mgr._groups.clear()

        with (
            patch("sova.runs.status.get_all_agent_statuses", AsyncMock(return_value=[])),
            patch.object(agents_router, "_build_activity_message", AsyncMock(return_value={"type": "activity"})),
            patch.object(agents_router, "_build_handoff_message", AsyncMock(return_value={"type": "handoff"})),
            patch.object(agents_router.asyncio, "sleep", fake_sleep),
        ):
            await asyncio.wait_for(mgr._produce_loop(None), timeout=5)

        # Ticks 0, 30 and 60: once on connect and then about a minute apart at the 2 s cadence.
        assert _no_real_work_items_build.await_count == 3

    async def test_a_changed_snapshot_reaches_the_sockets_as_work_items_changed_and_an_unchanged_one_sends_nothing(
        self,
    ) -> None:
        from sova.dashboard.services import snapshot_service

        mgr = _ConnectionManager()
        ws = _socket()
        mgr._groups[None] = [ws]
        payloads = iter([{"items": [1]}, {"items": [1]}, {"items": [1, 2]}])

        async def build() -> dict:
            return next(payloads)

        with patch.object(agents_router, "_ws_manager", mgr):
            for _ in range(3):
                await snapshot_service.refresh_snapshot("work_items", None, build)

        assert _sent_types(ws) == ["work_items_changed"]
        assert ws.send_json.await_args_list[0].args[0] == {"type": "work_items_changed"}


class TestGraphChangeReachesTheStatusSocket:
    """A rebuilt dependency graph tells open boards to reload, in single-project mode too (#1459)."""

    @staticmethod
    async def _rebuild_with_a_changed_graph() -> None:
        from sova.dashboard.services import work_item_service
        from sova.supervisor.dependency_graph import DependencyGraph

        def graph(title: str) -> DependencyGraph:
            from sova.adapters.base import Task

            return DependencyGraph([Task(id="1", title=title)])

        work_item_service.reset_graph_load_state()
        loads = [graph("old"), graph("new")]
        with patch.object(work_item_service, "load_dependency_graph", AsyncMock(side_effect=loads)):
            await work_item_service.load_ranking_graph(None)  # a cold build, awaited
            await work_item_service.load_ranking_graph(None)  # answers from it, rebuild runs behind
            await asyncio.gather(*work_item_service._graph_builds.values(), return_exceptions=True)
            await asyncio.gather(*work_item_service._graph_notify_tasks)
        work_item_service.reset_graph_load_state()

    def test_the_status_router_registers_itself_as_the_graph_change_listener(self) -> None:
        from sova.dashboard.services import work_item_service

        assert work_item_service._graph_change_listener is agents_router._on_graph_changed

    async def test_a_socket_registered_under_the_default_project_gets_work_items_changed(self, tmp_path: Path) -> None:
        mgr = _ConnectionManager()
        ws = _socket()
        mgr._groups[tmp_path.resolve()] = [ws]  # where a socket lands once a default project is set
        with (
            patch.object(agents_router, "_ws_manager", mgr),
            patch("sova.runs.pool.get_default_project_dir", return_value=tmp_path),
        ):
            await self._rebuild_with_a_changed_graph()

        assert _sent_types(ws) == ["work_items_changed"]

    async def test_a_socket_registered_under_none_gets_work_items_changed(self) -> None:
        mgr = _ConnectionManager()
        ws = _socket()
        mgr._groups[None] = [ws]  # no default project: the socket registers under None
        with (
            patch.object(agents_router, "_ws_manager", mgr),
            patch("sova.runs.pool.get_default_project_dir", return_value=None),
        ):
            await self._rebuild_with_a_changed_graph()

        assert _sent_types(ws) == ["work_items_changed"]
