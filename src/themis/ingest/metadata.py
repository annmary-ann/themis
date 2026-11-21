"""Stage 1 of the pipeline: judgment metadata from the dataset's Parquet files into Postgres.

Parsing is pure (``parse_rows``, ``deduplicate``) so it can be tested without a database;
``upsert_judgments`` and ``ingest_metadata`` do the I/O.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from typing import Any

import pyarrow.parquet as pq
from sqlalchemy import Connection, Engine, func, literal_column, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.sql import Executable

from themis.ingest.runs import finish_run, log_year, record_source_file, start_run
from themis.ingest.source import DatasetSource
from themis.storage.tables import judgments

STAGE = "metadata"
# Source fields that describe when the row was collected, not what the judgment says.
PROVENANCE_FIELDS = frozenset({"scraped_at"})
_WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class JudgmentRecord:
    """One judgment's metadata, normalised for storage."""

    source_path: str
    year: int
    title: str
    neutral_citation: str | None
    report_citation: str | None
    cnr: str | None
    petitioner: str | None
    respondent: str | None
    bench: tuple[str, ...]
    decision_date: date | None
    disposal_nature: str | None
    languages: tuple[str, ...]
    headnote: str | None
    source_scraped_at: datetime | None
    raw: Mapping[str, str | None]

    @property
    def record_hash(self) -> str:
        """Stable hash of everything except provenance, so unchanged rows aren't rewritten."""
        payload = asdict(self)
        payload.pop("source_scraped_at")
        payload["raw"] = {k: v for k, v in self.raw.items() if k not in PROVENANCE_FIELDS}
        encoded = json.dumps(payload, sort_keys=True, default=str).encode()
        return hashlib.sha256(encoded).hexdigest()


@dataclass(slots=True)
class YearStats:
    year: int
    rows_read: int = 0
    duplicates_dropped: int = 0
    skipped_no_path: int = 0
    invalid_dates: int = 0
    missing_neutral_citation: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    seconds: float = 0.0


@dataclass(slots=True)
class MetadataReport:
    run_id: int
    years: list[YearStats] = field(default_factory=list)
    total_in_database: int = 0

    def totals(self) -> YearStats:
        total = YearStats(year=0)
        for y in self.years:
            for name in YearStats.__slots__:
                if name != "year":
                    setattr(total, name, getattr(total, name) + getattr(y, name))
        return total

    def to_markdown(self) -> str:
        cols = (
            "year",
            "rows_read",
            "duplicates_dropped",
            "invalid_dates",
            "missing_neutral_citation",
            "inserted",
            "updated",
            "unchanged",
            "seconds",
        )
        lines = [
            f"Metadata ingest, run {self.run_id}",
            "",
            "| " + " | ".join(cols) + " |",
            "|" + "---|" * len(cols),
        ]
        for row in [*self.years, self.totals()]:
            values = [getattr(row, c) for c in cols]
            values[0] = "total" if row.year == 0 else row.year
            values[-1] = f"{row.seconds:.1f}"
            lines.append("| " + " | ".join(str(v) for v in values) + " |")
        lines += ["", f"Judgments in database: {self.total_in_database}"]
        return "\n".join(lines)


# ---------- parsing (pure) ----------


def _clean(value: object) -> str | None:
    if value is None:
        return None
    text = _WHITESPACE.sub(" ", str(value)).strip()
    return text or None


def parse_decision_date(value: str | None) -> date | None:
    """Parse the dataset's DD-MM-YYYY dates; anything else becomes None."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%d-%m-%Y").date()
    except ValueError:
        return None


def parse_scraped_at(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def split_list(value: str | None) -> tuple[str, ...]:
    """Split comma-separated fields such as the bench or the language list."""
    cleaned = _clean(value)
    if cleaned is None:
        return ()
    return tuple(part for part in (p.strip() for p in cleaned.split(",")) if part)


def record_year(row: Mapping[str, Any], file_year: int) -> int:
    """The judgment's own ``year`` field, falling back to the file it was listed in.

    A judgment can be listed in two yearly files (the year it was decided and the year
    its law report appeared), but both copies carry the same ``year``. Using that
    field, not the file, makes the copies identical so the second is a no-op.
    """
    value = _clean(row.get("year"))
    return int(value) if value is not None and value.isdigit() else file_year


def parse_rows(
    rows: Iterable[Mapping[str, Any]], year: int, stats: YearStats
) -> list[JudgmentRecord]:
    """Turn raw Parquet rows from the ``year`` file into records, counting what was
    dropped or incomplete."""
    records: list[JudgmentRecord] = []
    for row in rows:
        stats.rows_read += 1
        path = _clean(row.get("path"))
        if path is None:
            stats.skipped_no_path += 1
            continue
        raw_date = _clean(row.get("decision_date"))
        decided = parse_decision_date(raw_date)
        if raw_date and decided is None:
            stats.invalid_dates += 1
        neutral = _clean(row.get("case_id"))
        if neutral is None:
            stats.missing_neutral_citation += 1
        raw = {k: (None if v is None else str(v)) for k, v in row.items() if k != "raw_html"}
        records.append(
            JudgmentRecord(
                source_path=path,
                year=record_year(row, year),
                title=_clean(row.get("title")) or path,
                neutral_citation=neutral,
                report_citation=_clean(row.get("citation")),
                cnr=_clean(row.get("cnr")),
                petitioner=_clean(row.get("petitioner")),
                respondent=_clean(row.get("respondent")),
                bench=split_list(row.get("judge")),
                decision_date=decided,
                disposal_nature=_clean(row.get("disposal_nature")),
                languages=split_list(row.get("available_languages")),
                headnote=_clean(row.get("description")),
                source_scraped_at=parse_scraped_at(row.get("scraped_at")),
                raw=raw,
            )
        )
    return records


def deduplicate(records: Sequence[JudgmentRecord], stats: YearStats) -> list[JudgmentRecord]:
    """Keep one record per source_path: the most recently scraped one."""
    epoch = datetime.min.replace(tzinfo=UTC)
    best: dict[str, JudgmentRecord] = {}
    for record in records:
        current = best.get(record.source_path)
        if current is None or (record.source_scraped_at or epoch) >= (
            current.source_scraped_at or epoch
        ):
            best[record.source_path] = record
    stats.duplicates_dropped += len(records) - len(best)
    return list(best.values())


def read_parquet_rows(content: bytes) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = pq.read_table(io.BytesIO(content)).to_pylist()
    return rows


# ---------- database ----------


def upsert_judgments(
    conn: Connection, records: Sequence[JudgmentRecord], run_id: int, stats: YearStats
) -> None:
    """Insert new judgments and update changed ones; leave identical rows untouched."""
    if not records:
        return
    values = [
        {
            "source_path": r.source_path,
            "year": r.year,
            "neutral_citation": r.neutral_citation,
            "report_citation": r.report_citation,
            "cnr": r.cnr,
            "title": r.title,
            "petitioner": r.petitioner,
            "respondent": r.respondent,
            "bench": list(r.bench),
            "decision_date": r.decision_date,
            "disposal_nature": r.disposal_nature,
            "languages": list(r.languages),
            "headnote": r.headnote,
            "source_scraped_at": r.source_scraped_at,
            "raw": dict(r.raw),
            "record_hash": r.record_hash,
            "first_run_id": run_id,
            "last_changed_run_id": run_id,
        }
        for r in records
    ]
    base = insert(judgments).values(values)
    updatable = [
        c.name
        for c in judgments.columns
        if c.name not in {"id", "source_path", "first_run_id", "created_at", "updated_at"}
    ]
    upsert: Executable = base.on_conflict_do_update(
        index_elements=[judgments.c.source_path],
        set_={**{name: base.excluded[name] for name in updatable}, "updated_at": func.now()},
        where=judgments.c.record_hash.is_distinct_from(base.excluded.record_hash),
    ).returning(literal_column("(xmax = 0)").label("inserted"))
    written = conn.execute(upsert).scalars().all()
    stats.inserted += sum(1 for was_insert in written if was_insert)
    stats.updated += sum(1 for was_insert in written if not was_insert)
    stats.unchanged += len(records) - len(written)


def ingest_metadata(engine: Engine, source: DatasetSource, years: Sequence[int]) -> MetadataReport:
    """Ingest metadata for the given years. Each year commits on its own, so a failure
    part-way keeps the years already done, and a re-run simply skips unchanged rows."""
    run_id = start_run(engine, STAGE, {"years": list(years)})
    report = MetadataReport(run_id=run_id)
    try:
        for year in years:
            stats = YearStats(year=year)
            started = time.perf_counter()
            file = source.fetch(DatasetSource.metadata_key(year))
            records = deduplicate(parse_rows(read_parquet_rows(file.content), year, stats), stats)
            with engine.begin() as conn:
                record_source_file(conn, run_id, file.key, file.etag, file.size_bytes)
                upsert_judgments(conn, records, run_id, stats)
            stats.seconds = time.perf_counter() - started
            report.years.append(stats)
            log_year("metadata", stats)
        with engine.connect() as conn:
            report.total_in_database = conn.scalar(select(func.count()).select_from(judgments)) or 0
    except Exception as exc:
        finish_run(engine, run_id, "failed", [asdict(y) for y in report.years], error=repr(exc))
        raise
    finish_run(engine, run_id, "succeeded", [asdict(y) for y in report.years])
    return report
