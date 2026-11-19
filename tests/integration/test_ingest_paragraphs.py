"""Paragraph splitting against a real, migrated Postgres. Run with THEMIS_RUN_INTEGRATION=1."""

import gzip
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine, func, insert, select, text, update

from themis.db import make_engine
from themis.ingest import split as split_stage
from themis.ingest.paragraphs import split_judgment
from themis.ingest.runs import start_run
from themis.ingest.split import ingest_paragraphs
from themis.storage.tables import judgment_splits, judgment_texts, judgments, paragraphs

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]

FIXTURES = Path(__file__).parent.parent / "fixtures" / "judgments"
SAMPLES = ["2022_2_969_989", "2022_3_128_133"]  # one numbered, one unnumbered order


def load(source_path: str) -> str:
    with gzip.open(FIXTURES / f"{source_path}.txt.gz", "rt", encoding="utf-8") as f:
        return f.read()


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE paragraphs, judgment_splits, judgment_texts, judgments, "
                "ingest_source_files, ingest_runs RESTART IDENTITY CASCADE"
            )
        )
    run_id = start_run(engine, "fixture", {})
    with engine.begin() as conn:
        for path in SAMPLES:
            judgment_id = conn.execute(
                insert(judgments)
                .values(
                    source_path=path,
                    year=2022,
                    title=f"{path} versus State",
                    raw={},
                    record_hash="x",
                    first_run_id=run_id,
                    last_changed_run_id=run_id,
                )
                .returning(judgments.c.id)
            ).scalar_one()
            conn.execute(
                insert(judgment_texts).values(
                    judgment_id=judgment_id,
                    status="ok",
                    text=load(path),
                    pdf_sha256=path,
                    pdf_bytes=1,
                    extractor="fixture",
                    first_run_id=run_id,
                    last_changed_run_id=run_id,
                )
            )
    yield engine
    engine.dispose()


def _stored(engine: Engine, path: str) -> list[tuple[str, str | None, str]]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(paragraphs.c.kind, paragraphs.c.label, paragraphs.c.text)
            .join(judgments, judgments.c.id == paragraphs.c.judgment_id)
            .where(judgments.c.source_path == path)
            .order_by(paragraphs.c.ordinal)
        )
        return [(r.kind, r.label, r.text) for r in rows]


def test_paragraphs_are_stored_exactly_as_split(engine: Engine) -> None:
    report = ingest_paragraphs(engine, [2022])

    year = report.years[0]
    assert (year.judgments, year.split, year.numbered, year.fallback) == (2, 2, 1, 1)
    for path in SAMPLES:
        expected = [(p.kind, p.label, p.text) for p in split_judgment(load(path)).paragraphs]
        assert _stored(engine, path) == expected
    with engine.connect() as conn:
        split = conn.execute(
            select(judgment_splits).join(judgments).where(judgments.c.source_path == SAMPLES[0])
        ).one()
    assert (split.method, split.max_number, split.warnings) == ("numbered", 45, [])


def test_rerun_skips_unchanged_judgments(engine: Engine) -> None:
    ingest_paragraphs(engine, [2022])

    second = ingest_paragraphs(engine, [2022])

    assert (second.years[0].split, second.years[0].unchanged) == (0, 2)


def test_changed_text_is_resplit_and_old_paragraphs_replaced(engine: Engine) -> None:
    ingest_paragraphs(engine, [2022])
    with engine.begin() as conn:
        conn.execute(
            update(judgment_texts)
            .where(judgment_texts.c.judgment_id == 1)
            .values(text="1. Only one.\n2. And two.\n3. And three.")
        )

    report = ingest_paragraphs(engine, [2022])

    assert (report.years[0].split, report.years[0].unchanged) == (1, 1)
    assert [label for _, label, _ in _stored(engine, SAMPLES[0])] == ["1", "2", "3"]


def test_new_splitter_version_resplits_everything(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingest_paragraphs(engine, [2022])
    monkeypatch.setattr(split_stage, "SPLITTER_VERSION", "test-2")

    report = ingest_paragraphs(engine, [2022])

    assert report.years[0].split == 2
    with engine.connect() as conn:
        versions = set(conn.scalars(select(judgment_splits.c.splitter_version)))
        total = conn.scalar(select(func.count()).select_from(paragraphs))
    assert versions == {"test-2"}
    assert total == sum(len(split_judgment(load(p)).paragraphs) for p in SAMPLES)
