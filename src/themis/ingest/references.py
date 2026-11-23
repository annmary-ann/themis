"""Stage 5 runner: extract statute and case references from paragraphs and store them.

The rules live in ``themis.references.extract`` (pure, no database). This module decides
which judgments need (re)extraction and writes the results. A judgment is redone when
its paragraphs change (a re-split that changes them gives new ids) or ``EXTRACTOR_VERSION`` changes.

Headnote paragraphs are read for context (statutes are often first named there) but
their references are not stored: Themis never cites the reporter's headnotes.

Citations of SCR reports and neutral (INSC) citations are linked to the cited judgment
when it is in the corpus. Linking runs over every unlinked citation at the end of each
run, so a judgment cited before its year was ingested gets linked later.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import Connection, Engine, bindparam, delete, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from themis.ingest.runs import finish_run, log_year, refresh_statistics, start_run
from themis.references.extract import EXTRACTOR_VERSION, citation_key, extract_judgment
from themis.storage.tables import (
    judgment_references,
    judgments,
    paragraph_references,
    paragraphs,
)

STAGE = "references"
BATCH_SIZE = 50
LINKABLE_REPORTERS = ("SCR", "INSC")


@dataclass(slots=True)
class YearStats:
    year: int
    judgments: int = 0
    extracted: int = 0
    unchanged: int = 0
    provisions: int = 0
    citations: int = 0
    seconds: float = 0.0
    resolutions: Counter[str] = field(default_factory=Counter)

    def summary(self) -> dict[str, object]:
        data = asdict(self)
        data["resolutions"] = dict(self.resolutions)
        return data


@dataclass(slots=True)
class ReferenceReport:
    run_id: int
    years: list[YearStats] = field(default_factory=list)
    linked: int = 0  # citations linked to a judgment in the corpus during this run
    top_statutes: list[tuple[str, int]] = field(default_factory=list)

    def to_markdown(self) -> str:
        cols = ("year", "judgments", "extracted", "unchanged", "provisions", "citations", "seconds")
        lines = [f"Reference extraction (extractor v{EXTRACTOR_VERSION}), run {self.run_id}", ""]
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for y in self.years:
            row = [getattr(y, c) for c in cols]
            row[-1] = f"{y.seconds:.1f}"
            cells = [str(y.year)] + [f"{v:,}" if isinstance(v, int) else str(v) for v in row[1:]]
            lines.append("| " + " | ".join(cells) + " |")
        resolutions: Counter[str] = Counter()
        for y in self.years:
            resolutions.update(y.resolutions)
        total = sum(resolutions.values())
        if total:
            lines += ["", "How provisions' statutes were resolved:", ""]
            lines += [f"- {name}: {n:,} ({n / total:.1%})" for name, n in resolutions.most_common()]
        lines += ["", f"Citations newly linked to judgments in the corpus: {self.linked:,}"]
        if self.top_statutes:
            lines += ["", "Most cited statutes (all stored years, excluding inferred):", ""]
            lines += [f"- `{sid}`: {n:,}" for sid, n in self.top_statutes]
        return "\n".join(lines)


def paragraphs_hash(rows: Sequence[tuple[int, str]]) -> str:
    """Signature of a judgment's paragraphs: their ids and content hashes, in order."""
    joined = "\n".join(f"{pid}:{content_hash}" for pid, content_hash in rows)
    return hashlib.sha256(joined.encode()).hexdigest()


def _store(
    conn: Connection,
    judgment_id: int,
    rows: Sequence[Any],
    signature: str,
    run_id: int,
    stats: YearStats,
) -> None:
    conn.execute(
        delete(paragraph_references).where(paragraph_references.c.judgment_id == judgment_id)
    )
    records: list[dict[str, Any]] = []
    provision_count = citation_count = 0
    for row, refs in zip(rows, extract_judgment([r.text for r in rows]), strict=True):
        if row.kind == "preamble":
            continue
        for ref in refs.provisions:
            records.append(
                {
                    "paragraph_id": row.id,
                    "judgment_id": judgment_id,
                    "kind": ref.kind,
                    "statute_id": ref.statute.id,
                    "statute_name": ref.statute.name or None,
                    "provision": ref.provision,
                    "provision_base": ref.base,
                    "resolution": ref.statute.resolution,
                    "reporter": None,
                    "citation": None,
                    "surface": ref.surface,
                    "char_start": ref.char_start,
                    "char_end": ref.char_end,
                }
            )
            stats.resolutions[ref.statute.resolution] += 1
            provision_count += 1
        for cit in refs.citations:
            records.append(
                {
                    "paragraph_id": row.id,
                    "judgment_id": judgment_id,
                    "kind": "citation",
                    "statute_id": None,
                    "statute_name": None,
                    "provision": None,
                    "provision_base": None,
                    "resolution": None,
                    "reporter": cit.reporter,
                    "citation": cit.citation,
                    "surface": cit.surface,
                    "char_start": cit.char_start,
                    "char_end": cit.char_end,
                }
            )
            citation_count += 1
    if records:
        conn.execute(insert(paragraph_references), records)
    values = {
        "judgment_id": judgment_id,
        "paragraphs_sha256": signature,
        "extractor_version": EXTRACTOR_VERSION,
        "provision_count": provision_count,
        "citation_count": citation_count,
        "run_id": run_id,
    }
    upsert = pg_insert(judgment_references).values(values)
    conn.execute(
        upsert.on_conflict_do_update(
            index_elements=[judgment_references.c.judgment_id],
            set_={
                **{k: upsert.excluded[k] for k in values if k != "judgment_id"},
                "updated_at": func.now(),
            },
        )
    )
    stats.provisions += provision_count
    stats.citations += citation_count


def extract_year(engine: Engine, year: int, run_id: int) -> YearStats:
    stats = YearStats(year=year)
    started = time.perf_counter()
    with engine.connect() as conn:
        done = {
            row.judgment_id: row.paragraphs_sha256
            for row in conn.execute(
                select(judgment_references.c.judgment_id, judgment_references.c.paragraphs_sha256)
                .join(judgments, judgments.c.id == judgment_references.c.judgment_id)
                .where(
                    judgments.c.year == year,
                    judgment_references.c.extractor_version == EXTRACTOR_VERSION,
                )
            )
        }
        judgment_ids = list(
            conn.scalars(
                select(judgments.c.id)
                .where(
                    judgments.c.year == year, judgments.c.id.in_(select(paragraphs.c.judgment_id))
                )
                .order_by(judgments.c.id)
            )
        )
    pending = 0
    writer = engine.connect()
    transaction = writer.begin()
    try:
        for judgment_id in judgment_ids:
            stats.judgments += 1
            rows = writer.execute(
                select(
                    paragraphs.c.id, paragraphs.c.kind, paragraphs.c.text, paragraphs.c.content_hash
                )
                .where(paragraphs.c.judgment_id == judgment_id)
                .order_by(paragraphs.c.ordinal)
            ).all()
            signature = paragraphs_hash([(r.id, r.content_hash) for r in rows])
            if done.get(judgment_id) == signature:
                stats.unchanged += 1
                continue
            _store(writer, judgment_id, rows, signature, run_id, stats)
            stats.extracted += 1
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


def link_citations(engine: Engine) -> int:
    """Link unlinked SCR and INSC citations to judgments in the corpus. Returns the count."""
    with engine.begin() as conn:
        known: dict[str, int] = {}
        for row in conn.execute(
            select(judgments.c.id, judgments.c.report_citation, judgments.c.neutral_citation)
        ):
            for raw in (row.report_citation, row.neutral_citation):
                key = citation_key(raw) if raw else None
                if key:
                    known[key] = row.id
        unlinked = conn.scalars(
            select(paragraph_references.c.citation)
            .where(
                paragraph_references.c.kind == "citation",
                paragraph_references.c.cited_judgment_id.is_(None),
                paragraph_references.c.reporter.in_(LINKABLE_REPORTERS),
            )
            .distinct()
        ).all()
        updates = [{"c": c, "j": known[c]} for c in unlinked if c in known]
        if not updates:
            return 0
        result = conn.execute(
            update(paragraph_references)
            .where(
                paragraph_references.c.citation == bindparam("c"),
                paragraph_references.c.cited_judgment_id.is_(None),
            )
            .values(cited_judgment_id=bindparam("j")),
            updates,
        )
        return int(result.rowcount or 0)


def _top_statutes(engine: Engine, limit: int = 15) -> list[tuple[str, int]]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(paragraph_references.c.statute_id, func.count())
            .where(
                paragraph_references.c.statute_id.is_not(None),
                paragraph_references.c.resolution != "inferred",
            )
            .group_by(paragraph_references.c.statute_id)
            .order_by(func.count().desc())
            .limit(limit)
        )
        return [(str(r[0]), int(r[1])) for r in rows]


def ingest_references(engine: Engine, years: Sequence[int]) -> ReferenceReport:
    """Extract references from every split judgment in the given years."""
    run_id = start_run(engine, STAGE, {"years": list(years), "extractor": EXTRACTOR_VERSION})
    report = ReferenceReport(run_id=run_id)
    try:
        for year in years:
            report.years.append(extract_year(engine, year, run_id))
            log_year("references", report.years[-1])
        report.linked = link_citations(engine)
        report.top_statutes = _top_statutes(engine)
    except Exception as exc:
        finish_run(engine, run_id, "failed", [y.summary() for y in report.years], error=repr(exc))
        raise
    if any(y.extracted for y in report.years):
        refresh_statistics(engine, "paragraph_references")
    finish_run(engine, run_id, "succeeded", [y.summary() for y in report.years])
    return report
