"""Metadata ingest against a real, migrated Postgres. Run with THEMIS_RUN_INTEGRATION=1."""

import os
from collections.abc import Iterator
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import Engine, select, text

from themis.db import make_engine
from themis.ingest.metadata import ingest_metadata, read_parquet_rows
from themis.ingest.source import DatasetSource
from themis.storage.tables import ingest_runs, ingest_source_files, judgments, metadata

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]

FIXTURE = Path(__file__).parent.parent / "fixtures" / "metadata_2024_sample.parquet"


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(
            text("TRUNCATE judgments, ingest_source_files, ingest_runs RESTART IDENTITY CASCADE")
        )
    yield engine
    engine.dispose()


def _source(parquet: bytes, etag: str = "etag-1") -> DatasetSource:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/metadata/parquet/year=2024/metadata.parquet"
        return httpx.Response(200, content=parquet, headers={"ETag": f'"{etag}"'})

    return DatasetSource(
        "https://bucket.test", client=httpx.Client(transport=httpx.MockTransport(handler))
    )


def test_running_twice_is_idempotent(engine: Engine) -> None:
    parquet = FIXTURE.read_bytes()

    first = ingest_metadata(engine, _source(parquet), [2024])
    second = ingest_metadata(engine, _source(parquet), [2024])

    assert (first.years[0].inserted, first.years[0].updated) == (5, 0)
    assert (second.years[0].inserted, second.years[0].updated, second.years[0].unchanged) == (
        0,
        0,
        5,
    )
    assert first.total_in_database == second.total_in_database == 5


def test_changed_rows_are_updated_and_attributed_to_the_new_run(engine: Engine) -> None:
    rows = read_parquet_rows(FIXTURE.read_bytes())
    ingest_metadata(engine, _source(FIXTURE.read_bytes()), [2024])

    changed = [
        {**r, "title": "AMENDED TITLE"} if r["path"] == "2024_3_421_437" else r for r in rows
    ]
    buffer = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(changed), buffer)
    report = ingest_metadata(engine, _source(buffer.getvalue().to_pybytes(), etag="etag-2"), [2024])

    assert (report.years[0].updated, report.years[0].unchanged) == (1, 4)
    with engine.connect() as conn:
        row = conn.execute(
            select(
                judgments.c.title, judgments.c.first_run_id, judgments.c.last_changed_run_id
            ).where(judgments.c.source_path == "2024_3_421_437")
        ).one()
    assert row.title == "AMENDED TITLE"
    assert (row.first_run_id, row.last_changed_run_id) == (1, report.run_id)


def test_run_records_status_stats_and_source_etag(engine: Engine) -> None:
    report = ingest_metadata(engine, _source(FIXTURE.read_bytes(), etag="abc"), [2024])

    with engine.connect() as conn:
        run = conn.execute(select(ingest_runs).where(ingest_runs.c.id == report.run_id)).one()
        file = conn.execute(select(ingest_source_files)).one()
    assert run.status == "succeeded"
    assert run.params == {"years": [2024]}
    assert run.stats["years"][0]["inserted"] == 5
    assert run.finished_at is not None
    assert (file.key, file.etag, file.run_id) == (
        "metadata/parquet/year=2024/metadata.parquet",
        "abc",
        report.run_id,
    )


def test_failed_run_is_marked_failed(engine: Engine) -> None:
    broken = DatasetSource(
        "https://bucket.test",
        client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(503))),
    )

    with pytest.raises(httpx.HTTPStatusError):
        ingest_metadata(engine, broken, [2024])

    with engine.connect() as conn:
        status, error = conn.execute(select(ingest_runs.c.status, ingest_runs.c.error)).one()
    assert status == "failed"
    assert error is not None
    assert "503" in error


def test_schema_matches_migrations(engine: Engine) -> None:
    with engine.connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), metadata)

    assert diff == []
