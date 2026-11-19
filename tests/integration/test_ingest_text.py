"""Text extraction against a real, migrated Postgres. Run with THEMIS_RUN_INTEGRATION=1."""

import io
import os
import tarfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pypdfium2 as pdfium
import pytest
from sqlalchemy import Engine, select, text

from themis.db import make_engine
from themis.ingest import text as text_stage
from themis.ingest.metadata import ingest_metadata
from themis.ingest.source import DatasetSource
from themis.ingest.text import ingest_text
from themis.storage.tables import judgment_texts, judgments

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]

FIXTURES = Path(__file__).parent.parent / "fixtures"
REAL_PDF = (FIXTURES / "2022_17_840_844_EN.pdf").read_bytes()
METADATA = (FIXTURES / "metadata_2024_sample.parquet").read_bytes()


def blank_pdf() -> bytes:
    document = pdfium.PdfDocument.new()
    document.new_page(595, 842)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def make_tar(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


# The metadata fixture holds five 2024 judgments. The archive gives three of them a PDF
# (real, blank, corrupt), adds one PDF with no judgment, and leaves two judgments without.
ARCHIVE = make_tar(
    {
        "2024_10_108_125_EN.pdf": REAL_PDF,
        "2024_3_421_437_EN.pdf": blank_pdf(),
        "2024_12_708_718_EN.pdf": b"%PDF-1.7 corrupt",
        "2024_9_999_999_EN.pdf": REAL_PDF,
    }
)


class Bucket:
    def __init__(self, archive: bytes, etag: str = "tar-v1") -> None:
        self.archive, self.etag, self.archive_gets = archive, etag, 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("metadata.parquet"):
            return httpx.Response(200, content=METADATA, headers={"ETag": '"meta"'})
        headers = {"ETag": f'"{self.etag}"', "Content-Length": str(len(self.archive))}
        if request.method == "HEAD":
            return httpx.Response(200, headers=headers)
        self.archive_gets += 1
        return httpx.Response(200, content=self.archive, headers=headers)


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE judgment_texts, judgments, ingest_source_files, ingest_runs "
                "RESTART IDENTITY CASCADE"
            )
        )
    yield engine
    engine.dispose()


def _source(bucket: Bucket) -> DatasetSource:
    return DatasetSource(
        "https://bucket.test", client=httpx.Client(transport=httpx.MockTransport(bucket))
    )


def _statuses(engine: Engine) -> dict[str, str]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(judgments.c.source_path, judgment_texts.c.status).select_from(
                judgments.join(judgment_texts)
            )
        )
        return {r.source_path: r.status for r in rows}


def test_extracts_text_and_accounts_for_every_judgment(engine: Engine, tmp_path: Path) -> None:
    bucket = Bucket(ARCHIVE)
    ingest_metadata(engine, _source(bucket), [2024])

    report = ingest_text(engine, _source(bucket), [2024], tmp_path)

    year = report.years[0]
    assert (year.ok, year.empty, year.error, year.orphans, year.missing_pdfs) == (1, 1, 1, 1, 2)
    assert _statuses(engine) == {
        "2024_10_108_125": "ok",
        "2024_3_421_437": "empty",
        "2024_12_708_718": "error",
    }
    failures = {f.source_path: f.status for f in year.failures}
    assert failures == {
        "2024_3_421_437": "empty",
        "2024_12_708_718": "error",
        "2024_10_384_392": "missing",
        "2024_3_1009_1013": "missing",
    }
    with engine.connect() as conn:
        stored = conn.execute(
            select(judgment_texts.c.text, judgment_texts.c.page_count).where(
                judgment_texts.c.status == "ok"
            )
        ).one()
    assert stored.page_count == 5
    assert stored.text.count("\f") == 4


def test_rerun_uses_the_cache_and_skips_unchanged_pdfs(engine: Engine, tmp_path: Path) -> None:
    bucket = Bucket(ARCHIVE)
    ingest_metadata(engine, _source(bucket), [2024])
    ingest_text(engine, _source(bucket), [2024], tmp_path)

    second = ingest_text(engine, _source(bucket), [2024], tmp_path)

    year = second.years[0]
    assert bucket.archive_gets == 1  # downloaded once
    assert not year.downloaded
    assert (year.unchanged, year.ok, year.empty, year.error) == (3, 0, 0, 0)


def test_new_extractor_version_re_extracts(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket = Bucket(ARCHIVE)
    ingest_metadata(engine, _source(bucket), [2024])
    ingest_text(engine, _source(bucket), [2024], tmp_path)
    monkeypatch.setattr(text_stage, "EXTRACTOR", "pypdfium2 99.0")

    report = ingest_text(engine, _source(bucket), [2024], tmp_path)

    assert report.years[0].unchanged == 0
    assert report.years[0].ok == 1
