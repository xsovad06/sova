"""The runtime patch-target guard (``tests/patch_target_guard.py``, issue #1213) must catch what it claims to."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from sova.cli.commands import project
from sova.config import db_loader, loader
from tests import patch_target_guard as guard

pytest_plugins = ["pytester"]

_INI = "[pytest]\nasyncio_default_fixture_loop_scope = function\n"


def _offences(marker: str) -> list[str]:
    return [message for kind, message in guard._offences if kind == marker]


def test_the_guard_wraps_the_module_scope_bindings() -> None:
    assert project.load_config is not loader.load_config, "the hoisted binding should be the guard's wrapper"
    assert guard._wrappers[("sova.cli.commands.project", "load_config")] is project.load_config
    assert db_loader.invalidate_config_cache is not loader.invalidate_config_cache


def test_every_sova_module_is_imported_and_wrapped_before_the_first_test() -> None:
    """Coverage must not depend on which test imports a module first: under xdist that order follows the sharding."""
    assert "sova.runs.handoff" in sys.modules
    module = sys.modules["sova.dashboard.services.queue_service"]
    assert guard._wrappers[("sova.dashboard.services.queue_service", "load_config")] is module.load_config
    assert not any(name.endswith(".__main__") for name in sys.modules if name.startswith("sova."))


def test_patching_the_importing_module_is_not_an_offence(tmp_path: Path) -> None:
    with patch("sova.config.loader.load_config", return_value=MagicMock()):
        with patch("sova.cli.commands.project.load_config", return_value=MagicMock()):
            project.load_config(tmp_path)

    assert not guard._offences


def test_a_mock_left_bound_after_the_test_fails_it_and_is_restored(pytester: pytest.Pytester) -> None:
    pytester.makeini(_INI)
    pytester.makepyfile(
        """
from unittest.mock import MagicMock

def test_leaks():
    from sova.cli.commands import project

    project.load_config = MagicMock()

def test_after_the_leak():
    from unittest.mock import NonCallableMock

    from sova.cli.commands import project

    assert not isinstance(project.load_config, NonCallableMock)
"""
    )
    result = pytester.runpytest_inprocess("-p", "tests.patch_target_guard", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(["*still holds a mock*sova.cli.commands.project.load_config*"])
