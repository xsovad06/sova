"""Tests for the sandbox a code-editing step's Claude agent starts in (``agent.sandbox``, #1766)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from sova.awareness.auth.google_oauth import DEFAULT_CREDENTIALS_PATH, DEFAULT_TOKEN_PATH
from sova.config.models import AgentConfig, AwarenessConfig, ProjectConfig
from sova.core.steps import STEP_REGISTRY
from sova.core.steps.rebase import RebaseStep
from sova.core.steps.research import ResearchStep
from sova.ipc.codex_runtime import CodexRuntime
from sova.ipc.runtime import ClaudeCodeRuntime
from sova.llm.agent_sandbox import (
    _RELOCATED_CREDENTIALS,
    CHECK_TURN_LOCK,
    CREDENTIAL_PATHS,
    WORKTREE_HOOK_PATHS,
    sandbox_settings,
)
from sova.llm.cli_args import build_claude_cli_args, tool_turn_start
from sova.utils import check_turn


def _config(*, sandbox: bool = True) -> ProjectConfig:
    """Built inside each test, after the environment isolation removed any ``SOVA_*`` setting."""
    return ProjectConfig(agent=AgentConfig(sandbox=sandbox))


def _settings(args: list[str]) -> dict:
    assert args.count("--settings") == 1
    return json.loads(args[args.index("--settings") + 1])


@pytest.fixture(autouse=True)
def _no_relocated_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, _suffixes in _RELOCATED_CREDENTIALS:
        monkeypatch.delenv(name, raising=False)


class TestSandboxSettings:
    def test_commands_reach_no_host_and_never_leave_the_sandbox(self) -> None:
        sandbox = sandbox_settings(_config())["sandbox"]
        assert sandbox["enabled"] is True
        assert sandbox["failIfUnavailable"] is True
        assert sandbox["allowUnsandboxedCommands"] is False
        assert sandbox["network"] == {"deniedDomains": ["*"]}

    def test_only_the_temporary_folder_and_the_check_turn_lock_are_writable_outside_the_worktree(self) -> None:
        settings = sandbox_settings(_config())
        assert settings["sandbox"]["filesystem"]["allowWrite"] == [
            str(Path(tempfile.gettempdir()).resolve()),
            CHECK_TURN_LOCK,
        ]
        assert settings["permissions"]["blockWritesOutsideWorkingDirectories"] is True

    def test_the_tools_that_run_outside_the_sandbox_are_closed_by_rule(self) -> None:
        """WebSearch answered from inside a sandboxed agent, and hooks in ``~/.claude`` run outside it."""
        deny = sandbox_settings(_config())["permissions"]["deny"]
        assert {"WebFetch", "WebSearch", "Edit(~/.claude/**)"} <= set(deny)

    def test_the_worktrees_own_hooks_are_not_writable(self) -> None:
        """Claude Code 2.1.355 let a sandboxed agent's Edit tool rewrite a script in ``.claude/hooks``."""
        deny = sandbox_settings(_config())["permissions"]["deny"]
        assert {
            "Edit(.claude/settings.json)",
            "Edit(.claude/settings.local.json)",
            "Edit(.claude/hooks/**)",
        } <= set(deny)

    def test_every_credential_location_is_a_read_rule(self) -> None:
        deny = sandbox_settings(_config())["permissions"]["deny"]
        assert [f"Read({path})" for path in CREDENTIAL_PATHS] == [rule for rule in deny if rule.startswith("Read(")]

    def test_a_relocated_credential_store_is_hidden_where_it_moved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/srv/claude")
        monkeypatch.setenv("GH_CONFIG_DIR", "/srv/gh")
        monkeypatch.setenv("KUBECONFIG", os.pathsep.join(["/srv/kube/a", "/srv/kube/b"]))
        deny = sandbox_settings(_config())["permissions"]["deny"]
        assert {
            "Read(//srv/claude/.credentials.json)",
            "Read(//srv/claude/.claude.json)",
            "Edit(//srv/claude/**)",
            "Read(//srv/gh/**)",
            "Read(//srv/kube/a)",
            "Read(//srv/kube/b)",
        } <= set(deny)

    def test_a_projects_own_gmail_token_is_hidden_too(self) -> None:
        config = ProjectConfig(awareness=AwarenessConfig(gmail_token_path="/srv/tokens/gmail.pickle"))
        assert "Read(//srv/tokens/gmail.pickle)" in sandbox_settings(config)["permissions"]["deny"]

    @pytest.mark.parametrize("path", [DEFAULT_TOKEN_PATH, DEFAULT_CREDENTIALS_PATH])
    def test_the_google_paths_are_the_ones_the_awareness_code_uses(self, path: Path) -> None:
        assert f"~/.config/sova/{path.name}" in CREDENTIAL_PATHS
        assert path.parent.parts[-2:] == (".config", "sova")

    def test_the_lock_is_the_one_a_full_check_takes(self) -> None:
        assert check_turn._LOCK_PATH.parts[-3:] == Path(CHECK_TURN_LOCK).parts[-3:]

    @pytest.mark.parametrize("path", [*CREDENTIAL_PATHS, *WORKTREE_HOOK_PATHS])
    def test_no_path_uses_a_wildcard_linux_ignores(self, path: str) -> None:
        assert "*" not in path.removesuffix("/**")


class TestSandboxStart:
    def test_a_sandboxed_start_keeps_the_attribution_override_in_the_one_settings_value(self) -> None:
        start = tool_turn_start(_config(), pipeline_step=True, sandboxable=True)
        settings = _settings(build_claude_cli_args(start=start))
        assert settings == {"attribution": {"commit": "", "pr": ""}, **sandbox_settings(_config())}

    @pytest.mark.parametrize("sandboxable", [True, False])
    @pytest.mark.parametrize("sandbox", [True, False, None])
    def test_the_runtime_states_what_its_spawn_does(self, sandbox: bool | None, sandboxable: bool) -> None:
        config = None if sandbox is None else _config(sandbox=sandbox)
        spawned = bool(tool_turn_start(config, sandboxable=sandboxable).settings)
        assert ClaudeCodeRuntime().starts_sandboxed(config, sandboxable=sandboxable) is spawned
        assert CodexRuntime().starts_sandboxed(config, sandboxable=sandboxable) is False

    @pytest.mark.parametrize(
        ("sandbox", "sandboxable"),
        [(False, True), (None, True), (True, False)],
        ids=["setting off", "config not loaded", "step outside the sandbox"],
    )
    def test_no_other_start_passes_a_sandbox_or_permission_setting(
        self, sandbox: bool | None, sandboxable: bool
    ) -> None:
        config = None if sandbox is None else _config(sandbox=sandbox)
        start = tool_turn_start(config, pipeline_step=True, sandboxable=sandboxable)
        assert _settings(build_claude_cli_args(start=start)) == _settings(build_claude_cli_args())


class TestWhichStepsAreSandboxed:
    def test_the_steps_that_edit_code_without_committing(self) -> None:
        """A new step that starts an agent is sandboxed unless it says it cannot be."""
        dispatching = [cls for cls in STEP_REGISTRY.values() if cls.requires_tools]
        sandboxed = {cls.name for cls in dispatching if not cls.agent_outside_sandbox}
        assert sandboxed == {"develop", "check_new_code", "check_new_code_rules", "address_review"}
        assert {cls.name for cls in dispatching if cls.agent_outside_sandbox} == {
            "validate",
            "revalidate",
            "rearrange_commits",
            "monitor_ci",
            "address_external_findings",
            "address_sonarcloud_findings",
        }

    def test_the_two_steps_that_start_an_agent_without_the_tools_flag(self) -> None:
        """Conflict resolution runs in the sandbox; research reads the web and the tracker."""
        assert RebaseStep.agent_outside_sandbox is False
        assert ResearchStep.agent_outside_sandbox is True
