"""Automatic starts are held while the server runs older code than its checkout (issue #1675)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch

import pytest

from sova.config.models import ProjectConfig
from sova.runs import restart_hold
from sova.utils.version import CodeStaleness
from tests.conftest import drain_feed_persist

STALE = CodeStaleness("a" * 40, "b" * 40, True)
CURRENT = CodeStaleness("a" * 40, "a" * 40, False)


@pytest.fixture(autouse=True)
def _fresh_latch():
    restart_hold.reset_restart_notification()
    yield
    restart_hold.reset_restart_notification()


@pytest.fixture
async def _feed_settled() -> AsyncIterator[None]:
    """A start emits feed events: let their writes end before the test's loop closes under them."""
    yield
    await drain_feed_persist()


@pytest.mark.parametrize(
    ("staleness", "kwargs", "held"),
    [
        (STALE, {"autonomous": True}, True),
        (STALE, {"autonomous": False}, False),
        (CURRENT, {"autonomous": True}, False),
    ],
)
def test_only_an_automatic_new_start_is_held(staleness: CodeStaleness, kwargs: dict, held: bool) -> None:
    with patch.object(restart_hold, "get_code_staleness", return_value=staleness):
        refusal = restart_hold.restart_hold_refusal(**kwargs)

    assert (refusal is not None) is held
    if held:
        assert refusal["code"] == restart_hold.RESTART_REQUIRED_CODE
        assert "sova server restart" in refusal["error"]


def test_only_the_first_refusal_per_sha_pair_logs_at_info() -> None:
    """The supervisor retries every tick: one info line per (startup, checkout) pair, the rest at debug."""
    moved_again = CodeStaleness("a" * 40, "c" * 40, True)

    with (
        patch.object(restart_hold, "get_code_staleness", side_effect=[STALE, STALE, STALE, moved_again, moved_again]),
        patch.object(restart_hold, "log") as log,
    ):
        for _ in range(5):
            assert restart_hold.restart_hold_refusal(autonomous=True) is not None

    assert [c.kwargs["checkout_sha"] for c in log.info.call_args_list] == ["b" * 40, "c" * 40]
    assert log.debug.call_count == 3
    assert {c.args[0] for c in log.info.call_args_list + log.debug.call_args_list} == {"start.held_restart_required"}


def test_notifies_once_per_process_even_when_the_checkout_flips_back_and_forward() -> None:
    config = ProjectConfig()
    sequence = [CURRENT, STALE, STALE, CURRENT, STALE]

    with (
        patch.object(restart_hold, "get_code_staleness", side_effect=sequence),
        patch.object(restart_hold, "notify") as send,
    ):
        sent = [restart_hold.notify_restart_required_once(config, Path("/p")) for _ in sequence]

    assert sent == [False, True, False, False, False]
    send.assert_called_once()
    assert send.call_args.kwargs["kind"] == "needs_human"
    assert "needs_human" in config.notification.ntfy_events


def test_a_project_with_no_channel_leaves_the_notification_to_the_next() -> None:
    """A hub project with every channel off must not use up the one notification another project would send."""
    with (
        patch.object(restart_hold, "get_code_staleness", return_value=STALE),
        patch.object(restart_hold, "notify", side_effect=[False, True]) as send,
    ):
        sent = [restart_hold.notify_restart_required_once(ProjectConfig(), Path(p)) for p in ("/a", "/b", "/c")]

    assert sent == [False, True, False]
    assert [call.kwargs["project_dir"] for call in send.call_args_list] == [Path("/a"), Path("/b")]


@pytest.mark.usefixtures("no_launch_gh", "_feed_settled")
async def test_start_agent_holds_an_automatic_start(project_agents, fake_runtime) -> None:
    from sova.runs import lifecycle

    with (
        patch.object(restart_hold, "get_code_staleness", return_value=STALE),
        patch.object(restart_hold, "notify", return_value=True) as send,
    ):
        result = await lifecycle.start_agent("42", role="developer", autonomous=True)

    assert result["code"] == restart_hold.RESTART_REQUIRED_CODE
    assert project_agents.agents == {}
    send.assert_called_once()


@pytest.mark.usefixtures("no_launch_gh", "_feed_settled")
@pytest.mark.parametrize("autonomous", [True, False], ids=["automatic", "person"])
async def test_force_does_not_exempt_an_automatic_start(project_agents, fake_runtime, autonomous: bool) -> None:
    """Only a person's start passes the hold: a forced automatic start is held like any other (issue #1675)."""
    from sova.runs import lifecycle

    with (
        patch.object(restart_hold, "get_code_staleness", return_value=STALE),
        patch.object(restart_hold, "notify", return_value=True) as send,
    ):
        result = await lifecycle.start_agent("42", role="developer", autonomous=autonomous, force=True)

    if autonomous:
        assert result["code"] == restart_hold.RESTART_REQUIRED_CODE
        assert project_agents.agents == {}
        send.assert_called_once()
    else:
        assert result.get("code") != restart_hold.RESTART_REQUIRED_CODE, result
        send.assert_not_called()


@pytest.mark.usefixtures("_feed_settled")
@pytest.mark.parametrize("autonomous", [True, False], ids=["automatic", "person"])
async def test_start_command_holds_only_an_automatic_start(project_agents, fake_runtime, autonomous: bool) -> None:
    from sova.runs import lifecycle

    with (
        patch.object(restart_hold, "get_code_staleness", return_value=STALE),
        patch.object(restart_hold, "notify", return_value=True) as send,
    ):
        result = await lifecycle.start_command("agent-resume", autonomous=autonomous)

    if autonomous:
        assert result["code"] == restart_hold.RESTART_REQUIRED_CODE
        assert fake_runtime.spawn_calls == []
        send.assert_called_once()
    else:
        # The person's start went past the hold and spawned the command's agent.
        assert result.get("status") == "started", result
        assert len(fake_runtime.spawn_calls) == 1
        send.assert_not_called()
