"""Bookkeeping for pipeline runs: what ran, on which source files, and how it went."""

import logging
from dataclasses import asdict
from typing import Any, Literal

from sqlalchemy import Connection, Engine, func, insert, text, update

from themis.storage.tables import ingest_runs, ingest_source_files


def start_run(engine: Engine, stage: str, params: dict[str, Any]) -> int:
    with engine.begin() as conn:
        run_id = conn.execute(
            insert(ingest_runs).values(stage=stage, params=params).returning(ingest_runs.c.id)
        ).scalar_one()
    return int(run_id)


def finish_run(
    engine: Engine,
    run_id: int,
    status: Literal["succeeded", "failed"],
    stats: list[dict[str, Any]] | dict[str, Any],
    error: str | None = None,
) -> None:
    """Close a run. A list of stats is per year; a dict is one summary for the whole run."""
    with engine.begin() as conn:
        conn.execute(
            update(ingest_runs)
            .where(ingest_runs.c.id == run_id)
            .values(
                status=status,
                stats={"years": stats} if isinstance(stats, list) else stats,
                error=error,
                finished_at=func.now(),
            )
        )


def record_source_file(
    conn: Connection, run_id: int, key: str, etag: str | None, size_bytes: int
) -> None:
    """Record exactly which object version was read (the dataset updates every two months)."""
    conn.execute(
        insert(ingest_source_files).values(run_id=run_id, key=key, etag=etag, size_bytes=size_bytes)
    )


def log_year(stage: str, stats: Any) -> None:
    """Log a finished year's numeric stats as a ``year_finished`` event."""
    fields = {
        key: round(value, 1) if isinstance(value, float) else value
        for key, value in asdict(stats).items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    }
    logging.getLogger(f"themis.ingest.{stage}").info("year_finished", extra=fields)


def refresh_statistics(engine: Engine, *tables: str) -> None:
    """ANALYZE tables after a bulk load, so the planner sees the new rows at once.

    Without it, searches right after a large ingest can pick bad plans until autovacuum
    catches up: one filtered full-text query took 286 ms instead of 22 ms (ADR-0010).
    """
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
        for table in tables:
            conn.execute(text(f"ANALYZE {table}"))
