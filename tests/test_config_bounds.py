"""Bounds that live in the config model: rejected at save, and a stale stored value falls back to the default."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from sova.config.loader import load_config, out_of_range_findings
from sova.config.models import CIConfig, SupervisorConfig
from sova.utils.diagnostics import _check_out_of_range_settings

_STALE_TOML = "[ci]\nmax_fix_attempts = 5\npoll_interval = 30\n[supervisor]\npoll_interval_seconds = 10\n"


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


def test_stale_stored_value_loads_the_default_with_a_warning(tmp_path: Path) -> None:
    (tmp_path / "sova.toml").write_text(_STALE_TOML, encoding="utf-8")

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


def test_doctor_names_each_stale_stored_value(tmp_path: Path) -> None:
    (tmp_path / "sova.toml").write_text(_STALE_TOML, encoding="utf-8")

    checks = _check_out_of_range_settings(tmp_path)

    assert [(check.name, check.passed) for check in checks] == [
        ("ci.max_fix_attempts", False),
        ("supervisor.poll_interval_seconds", False),
    ]
    assert "outside >= 0, <= 3" in checks[0].detail


def test_no_findings_for_values_in_range(tmp_path: Path) -> None:
    (tmp_path / "sova.toml").write_text("[ci]\nmax_fix_attempts = 3\n", encoding="utf-8")

    assert out_of_range_findings(tmp_path) == []
