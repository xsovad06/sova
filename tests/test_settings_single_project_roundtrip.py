"""A save followed by a read in single-project mode returns the saved value (#1461).

`sova dashboard --project X` started from another directory gives a request no project context. The config
read used to fall back to the server's working directory while the save went to X's database, so a control's
read-back after a save showed another project's value. This runs the real settings service against a file
database for the startup project, with the working directory elsewhere: only the project fallback is faked.
"""

from __future__ import annotations


def test_every_settings_route_resolves_its_project_through_one_dependency() -> None:
    """Config reads and saves, secret routes and the rest of the router take the ``ActiveProject`` dependency, so the
    values and the secret state a page shows never describe different projects (#1461).

    The same AST scan ``tests/test_dashboard_project.py`` runs over every router, so an aliased import is caught too.
    """
    from pathlib import Path

    from sova.dashboard.routers import settings
    from tests.test_dashboard_project import _resolver_uses

    assert _resolver_uses(Path(settings.__file__).read_text(encoding="utf-8")) == []
