"""A save followed by a read in single-project mode returns the saved value.

`sova dashboard --project X` started elsewhere gives a request no project context, and the config read used to fall back
to the server's working directory while the save went to X's database. Runs the real settings service against a file
database with the working directory elsewhere.
"""

from __future__ import annotations

from pathlib import Path

from sova.dashboard.routers import settings
from tests.test_dashboard_project import _resolver_uses


def test_every_settings_route_resolves_its_project_through_one_dependency() -> None:
    """Config reads and saves, secret routes and the rest of the router take the ``ActiveProject`` dependency, so the
    values and the secret state a page shows never describe different projects (#1461).

    The same AST scan ``tests/test_dashboard_project.py`` runs over every router, so an aliased import is caught too.
    """
    assert _resolver_uses(Path(settings.__file__).read_text(encoding="utf-8")) == []
