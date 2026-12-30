"""Tests for sova.utils.env: spawn-boundary environment sanitization."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from sova.config import models as config_models
from sova.config.models import ProjectConfig
from sova.utils.env import (
    ANTHROPIC_CREDENTIAL_VARS,
    CODEX_CREDENTIAL_VARS,
    OPENAI_CREDENTIAL_VARS,
    PARENT_SESSION_VARS,
    PROVIDER_ROUTING_VARS,
    PYTEST_WORKERS_ENV_KEY,
    SCRUBBED_VARS,
    SERVICE_MANAGER_VARS,
    WORKER_CAP_SOURCE_ENV_KEY,
    pytest_worker_count,
    scrub_agent_env,
    scrub_check_env,
)


class TestScrubAgentEnv:
    def test_passthrough_ignores_blank_entries(self) -> None:
        env = {"CLAUDE_CODE_USE_VERTEX": "1", "PATH": "/bin"}
        assert scrub_agent_env(env, passthrough=["", "  ", None]) == {"PATH": "/bin"}  # type: ignore[list-item]

    def test_never_logs_values(self) -> None:
        """Scrubbed values may be credentials; only names are safe to log."""
        env = {"AWS_BEARER_TOKEN_BEDROCK": "super-secret-token"}
        with patch("sova.utils.env.log") as mock_log:
            scrub_agent_env(env)
            _, kwargs = mock_log.info.call_args
        assert "super-secret-token" not in repr(kwargs)
        assert kwargs["removed"] == ["AWS_BEARER_TOKEN_BEDROCK"]

    def test_extra_scrub_never_logs_values(self) -> None:
        env = {"ANTHROPIC_API_KEY": "sk-ant-secret"}
        with patch("sova.utils.env.log") as mock_log:
            scrub_agent_env(env, extra_scrub=["ANTHROPIC_API_KEY"])
            _, kwargs = mock_log.info.call_args
        assert "sk-ant-secret" not in repr(kwargs)
        assert kwargs["removed"] == ["ANTHROPIC_API_KEY"]


class TestScrubbedVarSets:
    def test_scrubbed_is_the_union(self) -> None:
        assert (
            SCRUBBED_VARS
            == PROVIDER_ROUTING_VARS
            | PARENT_SESSION_VARS
            | SERVICE_MANAGER_VARS
            | CODEX_CREDENTIAL_VARS
            | OPENAI_CREDENTIAL_VARS
        )

    def test_var_sets_are_disjoint(self) -> None:
        assert not (PROVIDER_ROUTING_VARS & PARENT_SESSION_VARS)
        assert not (PROVIDER_ROUTING_VARS & CODEX_CREDENTIAL_VARS)
        assert not (PARENT_SESSION_VARS & CODEX_CREDENTIAL_VARS)
        assert not (PROVIDER_ROUTING_VARS & OPENAI_CREDENTIAL_VARS)
        assert not (PARENT_SESSION_VARS & OPENAI_CREDENTIAL_VARS)
        assert not (CODEX_CREDENTIAL_VARS & OPENAI_CREDENTIAL_VARS)

    def test_credential_vars_are_not_scrubbed(self) -> None:
        """Guards the deliberate carve-out documented in sova/utils/env.py."""
        assert not (ANTHROPIC_CREDENTIAL_VARS & SCRUBBED_VARS)

    def test_openai_api_key_is_scrubbed_by_default(self) -> None:
        """OPENAI_API_KEY must never reach a spawned child; only the in-process
        litellm/OpenAI SDK read in litellm_provider.py may use it."""
        assert "OPENAI_API_KEY" in SCRUBBED_VARS
        assert "OPENAI_API_KEY" in OPENAI_CREDENTIAL_VARS

    def test_codex_api_key_is_scrubbed_by_default(self) -> None:
        assert "CODEX_API_KEY" in SCRUBBED_VARS
        assert "CODEX_API_KEY" in CODEX_CREDENTIAL_VARS


class TestScrubCheckEnv:
    """Project check commands must not inherit the orchestrator's database URL."""

    def test_reads_os_environ_by_default(self) -> None:
        from sova.utils.env import scrub_check_env

        with patch.dict("os.environ", {"SOVA_DATABASE_URL": "postgresql://team/sova"}):
            assert "SOVA_DATABASE_URL" not in scrub_check_env()


@contextmanager
def _machine(*, cpus: int, active: int | OSError = 1, available_gb: int | OSError = 64) -> Iterator[None]:
    """A machine with *cpus* cores, *active* agents and *available_gb* of free memory; an exception means unreadable."""
    memory = MagicMock()
    if isinstance(available_gb, OSError):
        memory_patch = patch("sova.utils.env.psutil.virtual_memory", side_effect=available_gb)
    else:
        memory.available = available_gb * 1024**3
        memory_patch = patch("sova.utils.env.psutil.virtual_memory", return_value=memory)
    leases = (
        patch("sova.utils.env.active_agent_count", side_effect=active)
        if isinstance(active, OSError)
        else patch("sova.utils.env.active_agent_count", return_value=active)
    )
    with patch("sova.utils.env.os.cpu_count", return_value=cpus), memory_patch, leases:
        yield


class TestPytestWorkerCap:
    """Concurrent full checks each ran `-n auto` across every core; SOVA splits the cores between agents."""

    @pytest.mark.parametrize(
        ("check_workers", "max_parallel_agents", "cpus", "expected"),
        [
            pytest.param(0, 4, 14, 3, id="cores split between the agents"),
            pytest.param(0, 2, 14, 7, id="default two agents"),
            pytest.param(0, 8, 14, 2, id="never below two workers"),
            pytest.param(0, 0, 14, 14, id="zero agents reads as one"),
            pytest.param(5, 4, 14, 5, id="a fixed count wins"),
        ],
    )
    def test_worker_count(self, check_workers: int, max_parallel_agents: int, cpus: int, expected: int) -> None:
        assert pytest_worker_count(check_workers, max_parallel_agents, cpu_count=cpus) == expected

    def test_the_floor_is_logged_when_memory_forces_it(self) -> None:
        with _machine(cpus=12, active=1, available_gb=1), patch("sova.utils.env.log") as log:
            env = scrub_check_env({}, config=ProjectConfig())
        assert env[PYTEST_WORKERS_ENV_KEY] == "2"
        assert log.info.call_args.kwargs["floor_applied"] is True
        assert log.info.call_args.kwargs["limited_by"] == "memory"

    def test_unreadable_leases_fall_back_to_the_static_split(self) -> None:
        with _machine(cpus=12, available_gb=64, active=OSError("denied")), patch("sova.utils.env.log") as log:
            env = scrub_check_env({}, config=ProjectConfig(max_parallel_agents=4))
        assert env[PYTEST_WORKERS_ENV_KEY] == "3"
        assert log.warning.call_args.args == ("env.worker_cap",)
        assert log.warning.call_args.kwargs["source"] == "fallback"
        assert "leases unreadable" in log.warning.call_args.kwargs["reason"]

    def test_unreadable_memory_falls_back_to_the_static_split(self) -> None:
        with _machine(cpus=12, active=3, available_gb=OSError("no vm stats")), patch("sova.utils.env.log") as log:
            env = scrub_check_env({}, config=ProjectConfig(max_parallel_agents=4))
        assert env[PYTEST_WORKERS_ENV_KEY] == "3"
        assert log.warning.call_args.args == ("env.worker_cap",)
        assert log.warning.call_args.kwargs["source"] == "fallback"
        assert "memory unreadable" in log.warning.call_args.kwargs["reason"]

    def test_operator_value_is_kept_and_logged(self) -> None:
        config = ProjectConfig(testing=config_models.TestingConfig(check_workers=5))
        with patch("sova.utils.env.log") as log:
            env = scrub_check_env({PYTEST_WORKERS_ENV_KEY: "11"}, config=config)
        assert env[PYTEST_WORKERS_ENV_KEY] == "11"
        assert log.info.call_args.kwargs == {"source": "operator", "workers": "11"}

    @pytest.mark.parametrize("source", ["config", "inherited", "operator", "computed"])
    def test_every_source_logs_at_info_for_a_real_check_and_at_debug_when_quiet(self, source: str) -> None:
        """A slow check must be explainable whichever source decided it; git commit and push stay quiet."""
        configs = {
            "config": (ProjectConfig(testing=config_models.TestingConfig(check_workers=5)), {}),
            "inherited": (ProjectConfig(), {PYTEST_WORKERS_ENV_KEY: "7", WORKER_CAP_SOURCE_ENV_KEY: "config"}),
            "operator": (ProjectConfig(), {PYTEST_WORKERS_ENV_KEY: "11"}),
            "computed": (ProjectConfig(), {}),
        }
        config, env = configs[source]
        with _machine(cpus=12, active=3, available_gb=64), patch("sova.utils.env.log") as log:
            scrub_check_env(env, config=config)
            assert log.info.call_args.kwargs["source"] == source
            log.debug.assert_not_called()
        with _machine(cpus=12, active=3, available_gb=64), patch("sova.utils.env.log") as log:
            scrub_check_env(env, config=config, quiet=True)
            assert log.debug.call_args.kwargs["source"] == source
            log.info.assert_not_called()

    def test_an_operator_value_is_not_marked(self) -> None:
        env = scrub_check_env({PYTEST_WORKERS_ENV_KEY: "11"}, config=ProjectConfig())
        assert WORKER_CAP_SOURCE_ENV_KEY not in env

    def test_without_a_config_the_project_config_is_loaded(self) -> None:
        loaded = ProjectConfig(testing=config_models.TestingConfig(check_workers=6))
        with patch("sova.config.loader.load_config", return_value=loaded):
            assert scrub_check_env({})[PYTEST_WORKERS_ENV_KEY] == "6"

    @pytest.mark.parametrize("error", [OSError("unreadable"), ValueError("bad override")], ids=["os", "value"])
    def test_other_load_failures_fall_back_to_the_default_split(self, error: Exception) -> None:
        with patch("sova.config.loader.load_config", side_effect=error), _machine(cpus=12, active=2, available_gb=64):
            assert scrub_check_env({})[PYTEST_WORKERS_ENV_KEY] == "6"

    def test_check_workers_rejects_a_negative_count(self) -> None:
        with pytest.raises(ValidationError):
            config_models.TestingConfig(check_workers=-1)
