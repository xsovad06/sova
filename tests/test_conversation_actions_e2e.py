"""End to end (issue #1545): an integrate run merged its PR and then failed, leaving the worktree and the local branch
behind; a conversation about the issue proposes the cleanup through the real ``sova_propose_action`` MCP tool, and
the user's confirm removes both.

Everything runs for real except the agent itself and GitHub: a temporary repository with a bare origin (the PR was
squash merged and its remote branch deleted, as GitHub leaves it), the dashboard app and its routes, the MCP tool
over the loopback client, the registry's cleanup with its git commands, the feed event and the Activity payload. A
fake runtime holds the conversation's turn open (only a running turn may propose), and ``gh`` answers that issue #42
is closed and that its PR was merged at the branch's tip.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from httpx import AsyncClient
from mcp.server.mcpserver import MCPServer

from sova.dashboard.services import conversation_service as svc
from sova.db.models import TaskRun
from sova.db.session import get_session
from sova.mcp.operator import register_operator_tools
from sova.utils.shell import ShellResult
from sova.utils.shell import run as real_run
from tests.conftest import drain_feed_persist
from tests.conversation_helpers import FakeProcess, FakeRuntime, drop_live_turns

pytestmark = pytest.mark.usefixtures("reset_db_rows")

_BRANCH = "feat/issue-42"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def integrated_repo(tmp_path: Path) -> tuple[Path, Path, str]:
    """Issue #42 as a failed integrate run leaves it: the PR squash merged on the remote and its branch deleted
    there, the local branch and its worktree still on disk. Returns (repo, worktree, the branch's tip)."""
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    for key, value in (("user.email", "t@example.com"), ("user.name", "T"), ("commit.gpgsign", "false")):
        _git(repo, "config", key, value)
    _git(repo, "remote", "add", "origin", str(origin))
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    _git(repo, "push", "-q", "-u", "origin", "main")
    _git(repo, "checkout", "-q", "-b", _BRANCH)
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-q", "-m", "feat: b")
    _git(repo, "push", "-q", "-u", "origin", _BRANCH)
    tip = _git(repo, "rev-parse", "HEAD").strip()
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--squash", _BRANCH)
    _git(repo, "commit", "-q", "-m", "feat: b (#43)")
    _git(repo, "push", "-q", "origin", "main")
    _git(repo, "push", "-q", "origin", "--delete", _BRANCH)
    _git(repo, "fetch", "-q", "--prune", "origin")
    worktree = repo / ".claude" / "worktrees" / "42"
    _git(repo, "worktree", "add", "-q", str(worktree), _BRANCH)
    return repo, worktree, tip


@pytest.fixture
def served(dashboard_app: Any, integrated_repo: tuple[Path, Path, str], monkeypatch: pytest.MonkeyPatch) -> Any:
    """The dashboard app serving the temporary repository as its single project."""
    from sova.dashboard.services import agent_pool, control_service, handoff_service

    repo = integrated_repo[0].resolve()
    monkeypatch.setattr(agent_pool, "_default_project_dir", agent_pool._default_project_dir)
    monkeypatch.setattr(handoff_service, "_default_project_dir", handoff_service._default_project_dir)
    pool = agent_pool._get_project_agents(agent_pool._DEFAULT_SLUG)
    monkeypatch.setattr(pool, "project_dir", pool.project_dir)
    monkeypatch.chdir(repo)
    control_service.set_project_dir(repo)
    handoff_service.set_project_dir(repo)
    return dashboard_app


@pytest.fixture
async def held_turn(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[dict[str, Any]]:
    """A fake runtime whose turns stay running until ``hold`` is set; the agent's proposal is made meanwhile."""
    hold = asyncio.Event()

    def turn(n: int) -> FakeProcess:
        return FakeProcess([json.dumps({"text": f"answer {n}"})], hold=hold)

    runtime = FakeRuntime(continues=False, script=turn)

    async def runtime_for(_project_dir: Path | None) -> Any:
        return runtime

    monkeypatch.setattr(svc, "runtime_for_async", runtime_for)
    await drop_live_turns()
    yield {"runtime": runtime, "hold": hold}
    hold.set()
    await drop_live_turns()


@pytest.fixture
def github_says_merged(integrated_repo: tuple[Path, Path, str]) -> Any:
    """``gh`` answers that #42 is closed and its PR was merged at the branch's tip; every git command runs for real."""
    prs = json.dumps([{"headRefOid": integrated_repo[2], "isCrossRepository": False}])

    async def fake_run(*args: str, **kwargs: Any) -> ShellResult:
        if args[0] == "gh":
            return ShellResult(0, "CLOSED\n" if args[1] == "issue" else prs, "")
        return await real_run(*args, **kwargs)

    with (
        patch("sova.git.worktree.run", side_effect=fake_run),
        patch("sova.git.worktree.resolve_gh_env", new_callable=AsyncMock, return_value=None),
        # The turn's issue snapshot and the Activity tab's title lookup read the tracker; neither is under test here.
        patch("sova.dashboard.services.mcp_service.explain_issue", new_callable=AsyncMock, return_value={}),
        patch("sova.dashboard.services.work_title_service._lookup_all", new_callable=AsyncMock),
    ):
        yield


async def _settle() -> None:
    for _ in range(300):
        if not svc._turns:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("turn never finished")


@pytest.mark.usefixtures("github_says_merged")
async def test_a_conversation_proposes_the_cleanup_and_confirming_removes_the_worktree_and_branch(
    served: Any, client: AsyncClient, integrated_repo: tuple[Path, Path, str], held_turn: dict[str, Any]
) -> None:
    repo, worktree, _tip = integrated_repo
    async with await get_session() as session:
        session.add(
            TaskRun(
                issue_number="42",
                role="integrate",
                status="failed",
                current_step="cleanup",
                branch_name=_BRANCH,
                worktree_path=str(worktree),
                pr_number=43,
                error_message="post-merge cleanup failed",
            )
        )
        await session.commit()

    # The operator asks about the issue; the agent's turn is running while it proposes.
    opened = await client.post("/api/conversations", json={"issue": "42", "message": "Why is #42 still around?"})
    assert opened.status_code == 200, opened.text
    cid = opened.json()["conversation"]["id"]
    tools = MCPServer(name="turn")
    register_operator_tools(
        tools, project_dir=repo, transport=httpx.ASGITransport(app=served), read_only=True, conversation_id=cid
    )
    proposed = await tools.call_tool(
        "sova_propose_action",
        {"kind": "cleanup_after_run", "params": {"issue": 42}, "reason": "PR #43 merged, then integrate failed"},
    )

    told = proposed.structured_content
    assert told["blocked"] == ""
    assert told["lines"] == [f"Remove worktree {worktree.resolve()} ({_BRANCH})", f"Delete local branch {_BRANCH}"]
    assert worktree.exists(), "proposing must remove nothing"
    card = (await client.get(f"/api/conversations/{cid}")).json()["proposals"][0]
    assert card["status"] == "pending"

    confirmed = await client.post(
        f"/api/conversations/{cid}/proposals/{card['id']}/confirm", json={"fingerprint": card["preview"]["fingerprint"]}
    )

    body = confirmed.json()
    assert body["outcome"] == "executed", body
    assert body["proposal"]["status"] == "executed"
    assert not worktree.exists()
    assert _git(repo, "branch", "--list", _BRANCH) == ""
    assert _BRANCH not in _git(repo, "worktree", "list")

    # One Activity line for the confirmed action.
    await drain_feed_persist()
    activity = (await client.get("/api/feed/activity?tz=UTC")).json()
    lines = [entry for entry in activity["today"] if entry["key"].startswith("event:")]
    assert [(e["text"], e["issue_number"]) for e in lines] == [("Done from a conversation: Clean up after #42", "42")]

    # The agent's next turn is told what the operator decided.
    held_turn["hold"].set()
    await _settle()
    await client.post(f"/api/conversations/{cid}/messages", json={"text": "Is it clean now?"})
    await _settle()
    prompt = held_turn["runtime"].calls[-1]["prompt"]
    assert f"#{card['id']} cleanup_after_run" in prompt
    assert "Status: executed" in prompt
