"""Alembic environment: runs migrations against THEMIS_DATABASE_URL."""

from logging.config import fileConfig

from alembic import context

from themis.db import make_engine
from themis.storage.tables import metadata

if context.config.config_file_name is not None:
    fileConfig(context.config.config_file_name)

# Migrations are hand-written; this metadata lets `alembic check` and tests compare them.
target_metadata = metadata


def run_migrations_online() -> None:
    with make_engine().connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


run_migrations_online()
