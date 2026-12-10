"""A hand-run Alembic command acts only on a database its caller named.

``alembic.ini`` used to pin the repository's own ``.claude/sova.db``, and ``env.py`` preferred it over
``SOVA_DATABASE_URL``, so a hand-run ``alembic downgrade`` acted on that database whatever the caller meant.
"""

from __future__ import annotations

import configparser
from argparse import Namespace
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config

INI = Path(__file__).resolve().parent.parent / "sova" / "db" / "alembic.ini"


def _cfg(*x_args: str) -> Config:
    return Config(str(INI), cmd_opts=Namespace(x=list(x_args)))


def test_the_ini_pins_no_database() -> None:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(INI, encoding="utf-8")

    assert not parser.get("alembic", "sqlalchemy.url", fallback="")


def test_an_unnamed_database_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError, match="db_url"):
        command.current(_cfg())


def test_a_database_named_with_x_db_url_is_used(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SOVA_DATABASE_URL", raising=False)
    db = tmp_path / "named.db"

    command.current(_cfg(f"db_url=sqlite+aiosqlite:///{db}"))

    assert db.exists()


def test_sova_database_url_names_the_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db = tmp_path / "from-env.db"
    monkeypatch.setenv("SOVA_DATABASE_URL", f"sqlite+aiosqlite:///{db}")

    command.current(_cfg())

    assert db.exists()
