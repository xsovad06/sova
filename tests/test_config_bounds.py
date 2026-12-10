"""Bounds that live in the config model: rejected at save, and a stale stored value falls back to the default."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from sova.config.loader import load_config, out_of_range_findings
from sova.config.models import CIConfig, SupervisorConfig
from sova.utils.diagnostics import _check_out_of_range_settings

_STALE = {"ci": {"max_fix_attempts": 5, "poll_interval": 30}, "supervisor": {"poll_interval_seconds": 10}}

Seed = Callable[..., None]


@pytest.mark.parametrize(
    ("model", "field", "value"),
    [
        (CIConfig, "max_fix_attempts", 4),
        (CIConfig, "max_fix_attempts", -1),
        (SupervisorConfig, "poll_interval_seconds", 59),
    ],
)
def test_out_of_range_value_is_rejected(model: type, field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        model(**{field: value})


def test_stale_stored_value_loads_the_default_with_a_warning(tmp_path: Path, seed_config: Seed) -> None:
    seed_config(tmp_path, _STALE)

    with capture_logs() as logs:
        cfg = load_config(tmp_path)

    assert cfg.ci.max_fix_attempts == 2
    assert cfg.supervisor.poll_interval_seconds == 120
    # A value in range beside the dropped one is kept.
    assert cfg.ci.poll_interval == 30
    warnings = {entry["key"]: entry["allowed"] for entry in logs if entry["event"] == "loader.setting_out_of_range"}
    assert warnings == {"ci.max_fix_attempts": ">= 0, <= 3", "supervisor.poll_interval_seconds": ">= 60"}


def test_out_of_range_env_override_still_fails_the_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOVA_CI_MAX_FIX_ATTEMPTS", "7")

    with pytest.raises(RuntimeError, match="max_fix_attempts: Input should be less than or equal to 3"):
        load_config(tmp_path)


def test_doctor_names_each_stale_stored_value(tmp_path: Path, seed_config: Seed) -> None:
    seed_config(tmp_path, _STALE)

    checks = _check_out_of_range_settings(tmp_path)

    assert [(check.name, check.passed) for check in checks] == [
        ("ci.max_fix_attempts", False),
        ("supervisor.poll_interval_seconds", False),
    ]
    assert "outside >= 0, <= 3" in checks[0].detail


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        pytest.param("agent", "max_issue_budget", -1, id="spending-limit"),
        pytest.param("output", "step_retention_days", 0, id="retention-window"),
    ],
)
def test_a_spending_limit_or_retention_window_never_falls_back(
    tmp_path: Path, seed_config: Seed, section: str, field: str, value: int
) -> None:
    """The default would allow spend, or a history sweep, that the operator's value refused."""
    seed_config(tmp_path, {section: {field: value}})

    with pytest.raises(RuntimeError, match=field):
        load_config(tmp_path)
    assert out_of_range_findings(tmp_path) == []


def test_no_findings_for_values_in_range(tmp_path: Path, seed_config: Seed) -> None:
    seed_config(tmp_path, ci={"max_fix_attempts": 3})

    assert out_of_range_findings(tmp_path) == []


def test_no_default_is_claimed_when_another_error_fails_the_load(tmp_path: Path, seed_config: Seed) -> None:
    seed_config(tmp_path, ci={"max_fix_attempts": 5, "poll_interval": "soon"})

    with pytest.raises(RuntimeError):
        load_config(tmp_path)
    assert out_of_range_findings(tmp_path) == []


def test_stale_stored_value_shadowed_by_an_env_override_is_not_reported(
    tmp_path: Path, seed_config: Seed, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_config(tmp_path, ci={"max_fix_attempts": 5})
    monkeypatch.setenv("SOVA_CI_MAX_FIX_ATTEMPTS", "1")

    assert out_of_range_findings(tmp_path) == []
    assert load_config(tmp_path).ci.max_fix_attempts == 1


def test_unreadable_settings_database_is_not_a_clean_scan(tmp_path: Path, seed_config: Seed) -> None:
    from sova.config import db_loader

    seed_config(tmp_path, ci={"max_fix_attempts": 3})

    def failing_load(project_dir: Path) -> Any:
        db_loader._read_state.failed = True
        return None

    with (
        patch.object(db_loader, "_try_load_from_db", side_effect=failing_load),
        pytest.raises(RuntimeError, match="settings database could not be read"),
    ):
        out_of_range_findings(tmp_path)


def test_no_default_is_claimed_when_the_default_then_fails_a_cross_field_check(
    tmp_path: Path, seed_config: Seed
) -> None:
    seed_config(tmp_path, review={"revise_severity": 11, "block_severity": 2})

    with pytest.raises(RuntimeError):
        load_config(tmp_path)
    assert out_of_range_findings(tmp_path) == []
