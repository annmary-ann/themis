"""Checks against a real, migrated Postgres. Run with THEMIS_RUN_INTEGRATION=1."""

import os

import pytest
from sqlalchemy import text

from themis.db import make_engine

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]


def test_required_extensions_are_installed() -> None:
    with make_engine().connect() as conn:
        installed = set(conn.scalars(text("SELECT extname FROM pg_extension")))

    assert {"vector", "pg_trgm"} <= installed


def test_vector_distance_works() -> None:
    with make_engine().connect() as conn:
        distance = conn.scalar(text("SELECT '[1,0]'::vector <-> '[0,0]'::vector"))

    assert distance == pytest.approx(1.0)
