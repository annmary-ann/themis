"""Create the themis_test database if it doesn't exist.

Integration tests truncate tables, so they must never run against the dev database.
Used by `uv run poe test-integration`; connects with THEMIS_DATABASE_URL's credentials.
"""

import os

import psycopg
from psycopg import sql

url = os.environ["THEMIS_DATABASE_URL"]
target = url.rsplit("/", 1)[1]
admin_url = url.rsplit("/", 1)[0] + "/postgres"

with psycopg.connect(admin_url, autocommit=True) as conn:
    exists = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (target,)).fetchone()
    if not exists:
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(target)))
        print(f"created database {target}")
