"""Tests for the supervisor daemon registry service (sova/dashboard/services/daemon_registry.py)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sova.dashboard.services import daemon_registry


@pytest.fixture(autouse=True)
def _isolated_registry() -> Iterator[None]:
    """Give each test its own registry and put the module's back afterwards."""
    original = daemon_registry.get_registry()
    daemon_registry.set_daemon_registry({})
    try:
        yield
    finally:
        daemon_registry.set_daemon_registry(original)


class TestGetDaemon:
    def test_finds_the_daemon_registered_for_a_project(self, tmp_path: Path) -> None:
        daemon = MagicMock()
        daemon_registry.register_daemon(tmp_path, daemon)

        assert daemon_registry.get_daemon(tmp_path) is daemon

    def test_other_project_has_no_daemon(self, tmp_path: Path) -> None:
        daemon_registry.register_daemon(tmp_path / "a", MagicMock())

        assert daemon_registry.get_daemon(tmp_path / "b") is None

    def test_no_project_falls_back_to_the_sole_entry(self) -> None:
        daemon = MagicMock()
        daemon_registry.set_daemon_registry({"/only/project": daemon})

        assert daemon_registry.get_daemon() is daemon

    def test_no_project_and_empty_registry(self) -> None:
        assert daemon_registry.get_daemon() is None


class TestUnregisterDaemon:
    def test_no_project_removes_the_sole_entry(self) -> None:
        daemon_registry.set_daemon_registry({"/only/project": MagicMock()})

        daemon_registry.unregister_daemon(None)

        assert daemon_registry.get_registry() == {}


class TestLifecycleLock:
    def test_same_project_shares_one_lock(self, tmp_path: Path) -> None:
        assert daemon_registry.get_lifecycle_lock(tmp_path) is daemon_registry.get_lifecycle_lock(tmp_path)
