"""Stage 3 runner: split each judgment's text into paragraphs and store them.

The splitting rules live in ``themis.ingest.paragraphs`` (pure, no database). This module
only decides what needs (re)splitting and writes the results. A judgment is re-split
when its text changes or when ``SPLITTER_VERSION`` changes; otherwise it's skipped.
"""

from __future__ import annotations

import hashlib
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from sqlalchemy import Connection, Engine, delete, func, insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from themis.ingest.paragraphs import SPLITTER_VERSION, Paragraph, SplitResult, split_judgment
from themis.ingest.runs import finish_run, log_year, refresh_statistics, start_run
from themis.storage.tables import judgment_splits, judgment_texts, judgments, paragraphs

STAGE = "paragraphs"
BATCH_SIZE = 50
MAX_REPORTED_WARNINGS = 30


@dataclass(slots=True)
class YearStats:
    year: int
    judgments: int = 0
    split: int = 0
    rewritten: int = 0  # split, and the paragraphs changed (so they got new ids)
    unchanged: int = 0
    numbered: int = 0
    fallback: int = 0
    with_warnings: int = 0
    paragraphs: int = 0
    seconds: float = 0.0
    paragraphs_per_judgment: list[int] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        data = asdict(self)
        data.pop("paragraphs_per_judgment")
        data["warnings"] = [{"source_path": p, "warning": w} for p, w in self.warnings]
        data["median_paragraphs"] = (
            statistics.median(self.paragraphs_per_judgment)
            if self.paragraphs_per_judgment
            else None
        )
        return data


@dataclass(slots=True)
class SplitReport:
    run_id: int
    years: list[YearStats] = field(default_factory=list)

    def to_markdown(self) -> str:
        cols = ("year", "judgments", "split", "rewritten", "unchanged", "numbered",
                "fallback", "with_warnings", "paragraphs", "seconds")  # fmt: skip
        lines = [f"Paragraph splitting (splitter v{SPLITTER_VERSION}), run {self.run_id}", ""]
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for y in self.years:
            row = [getattr(y, c) for c in cols]
            row[-1] = f"{y.seconds:.1f}"
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        done = sum(y.split for y in self.years)
        clean = done - sum(y.with_warnings for y in self.years)
        if done:
            lines += ["", f"Split without warnings: {clean}/{done} = {clean / done:.1%}"]
        warnings = [w for y in self.years for w in y.warnings]
        if warnings:
            lines += ["", f"Warnings ({len(warnings)}):"]
            shown = warnings[:MAX_REPORTED_WARNINGS]
            lines += [f"- `{path}`: {warning}" for path, warning in shown]
            if len(warnings) > MAX_REPORTED_WARNINGS:
                lines.append(f"- ... and {len(warnings) - MAX_REPORTED_WARNINGS} more")
        return "\n".join(lines)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# Paragraph columns compared to decide whether a re-split changed anything.
_COMPARED = ("ordinal", "kind", "number", "label", "text", "page_start", "page_end",
             "char_start", "char_end", "opinion", "opinion_label")  # fmt: skip


def _paragraph_row(judgment_id: int, p: Paragraph) -> dict[str, object]:
    row: dict[str, object] = {name: getattr(p, name) for name in _COMPARED}
    row["judgment_id"] = judgment_id
    row["content_hash"] = hashlib.sha256(p.text.encode()).hexdigest()
    return row


def _store(
    conn: Connection, judgment_id: int, text_hash: str, result: SplitResult, run_id: int
) -> bool:
    """Replace a judgment's paragraphs and record how the split went.

    Paragraphs are rewritten only if they changed. Rewriting gives them new ids, which
    makes the references stage redo the judgment and would break eval labels that point
    at paragraph ids, so a splitter change that leaves a judgment alone keeps its ids.
    Returns whether the paragraphs were rewritten.
    """
    columns = [paragraphs.c[name] for name in _COMPARED]
    stored = [
        tuple(row)
        for row in conn.execute(
            select(*columns)
            .where(paragraphs.c.judgment_id == judgment_id)
            .order_by(paragraphs.c.ordinal)
        )
    ]
    fresh = [tuple(getattr(p, name) for name in _COMPARED) for p in result.paragraphs]
    changed = stored != fresh
    if changed:
        conn.execute(delete(paragraphs).where(paragraphs.c.judgment_id == judgment_id))
        if result.paragraphs:
            conn.execute(
                insert(paragraphs), [_paragraph_row(judgment_id, p) for p in result.paragraphs]
            )
    values = {
        "judgment_id": judgment_id,
        "text_sha256": text_hash,
        "splitter_version": SPLITTER_VERSION,
        "method": result.method,
        "paragraph_count": len(result.paragraphs),
        "numbered_count": result.numbered_count,
        "max_number": result.max_number,
        "warnings": result.warnings,
        "opinion_count": result.opinion_count,
        "run_id": run_id,
    }
    upsert = pg_insert(judgment_splits).values(values)
    conn.execute(
        upsert.on_conflict_do_update(
            index_elements=[judgment_splits.c.judgment_id],
            set_={
                **{k: upsert.excluded[k] for k in values if k != "judgment_id"},
                "updated_at": func.now(),
            },
        )
    )
    return changed


def split_year(engine: Engine, year: int, run_id: int) -> YearStats:
    stats = YearStats(year=year)
    started = time.perf_counter()
    query = (
        select(
            judgments.c.id,
            judgments.c.source_path,
            judgment_texts.c.text,
            judgment_splits.c.text_sha256,
            judgment_splits.c.splitter_version,
        )
        .select_from(
            judgments.join(judgment_texts).outerjoin(
                judgment_splits, judgment_splits.c.judgment_id == judgments.c.id
            )
        )
        .where(judgments.c.year == year, judgment_texts.c.status == "ok")
        .order_by(judgments.c.id)
    )
    with engine.connect() as reader:
        rows = reader.execute(query.execution_options(yield_per=BATCH_SIZE))
        pending = 0
        writer = engine.connect()
        transaction = writer.begin()
        try:
            for row in rows:
                stats.judgments += 1
                text_hash = _text_hash(row.text)
                if row.text_sha256 == text_hash and row.splitter_version == SPLITTER_VERSION:
                    stats.unchanged += 1
                    continue
                result = split_judgment(row.text)
                if _store(writer, row.id, text_hash, result, run_id):
                    stats.rewritten += 1
                stats.split += 1
                stats.paragraphs += len(result.paragraphs)
                stats.paragraphs_per_judgment.append(len(result.paragraphs))
                setattr(stats, result.method, getattr(stats, result.method) + 1)
                if result.warnings:
                    stats.with_warnings += 1
                    stats.warnings += [(row.source_path, w) for w in result.warnings]
                pending += 1
                if pending >= BATCH_SIZE:
                    transaction.commit()
                    transaction = writer.begin()
                    pending = 0
            transaction.commit()
        except Exception:
            transaction.rollback()
            raise
        finally:
            writer.close()
    stats.seconds = time.perf_counter() - started
    return stats


def ingest_paragraphs(engine: Engine, years: Sequence[int]) -> SplitReport:
    """Split every judgment with extracted text in the given years."""
    run_id = start_run(engine, STAGE, {"years": list(years), "splitter": SPLITTER_VERSION})
    report = SplitReport(run_id=run_id)
    try:
        for year in years:
            report.years.append(split_year(engine, year, run_id))
            log_year("paragraphs", report.years[-1])
    except Exception as exc:
        finish_run(engine, run_id, "failed", [y.summary() for y in report.years], error=repr(exc))
        raise
    if any(y.split for y in report.years):
        refresh_statistics(engine, "paragraphs", "judgment_splits")
    finish_run(engine, run_id, "succeeded", [y.summary() for y in report.years])
    return report
