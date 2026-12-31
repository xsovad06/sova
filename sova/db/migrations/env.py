"""Alembic environment for SOVA migrations.

Supports two modes:
1. Programmatic (from session.py): connection passed via config.attributes
2. CLI (`alembic upgrade head`): creates its own async engine, on the database the caller named
   (`-x db_url=...`, `SOVA_DATABASE_URL`, or a `sqlalchemy.url` set on the Config), never a guessed one
"""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import create_async_engine

from sova.db.models import Base
from sova.db.session import _get_database_url

config = context.config
# Only for the `alembic` command: fileConfig() replaces the root logger's handlers, so a server that migrated a database
# at its start would lose its log file's library messages and print the rest of its life in Alembic's format.
if config.config_file_name is not None and config.attributes.get("connection") is None:
    # Keep loggers created before a migration (httpx, the app's own) alive: the default disables them process-wide.
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _named_database_url() -> str:
    """The database a CLI run acts on, which its caller must name: a migration is never pointed at a default."""
    url = config.get_main_option("sqlalchemy.url") or context.get_x_argument(as_dictionary=True).get("db_url")
    if url:
        return url
    if os.environ.get("SOVA_DATABASE_URL"):
        return _get_database_url()
    raise RuntimeError(
        "Name the database to migrate: alembic -x db_url=sqlite+aiosqlite:////path/to/project/.claude/sova.db "
        "<command>, or set SOVA_DATABASE_URL"
    )


def run_migrations_offline() -> None:
    """Generate SQL scripts without connecting to the database."""
    url = _named_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def _do_run_migrations(connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live database.

    If a connection is passed via config.attributes (programmatic mode),
    use it directly. Otherwise create a new async engine (CLI mode).
    """
    connectable = config.attributes.get("connection")

    if connectable is not None:
        _do_run_migrations(connectable)
        return

    asyncio.run(_run_async_migrations())


async def _run_async_migrations() -> None:
    url = _named_database_url()
    connectable = create_async_engine(url, poolclass=pool.NullPool)

    async with connectable.connect() as connection:
        await connection.run_sync(_do_run_migrations)

    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
