"""Stage 2 of the pipeline: download the yearly PDF archives and extract each judgment's text.

See ADR-0006. PDFs are read from the archive in memory and never unpacked to disk.
A re-run skips any PDF whose SHA-256 and extractor version are unchanged.
"""

from __future__ import annotations

import hashlib
import re
import statistics
import tarfile
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
from sqlalchemy import Connection, Engine, func, literal_column, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.sql import Executable

from themis.ingest.runs import finish_run, log_year, record_source_file, start_run
from themis.ingest.source import CachedArchive, DatasetSource
from themis.storage.tables import judgment_texts, judgments

STAGE = "text"
EXTRACTOR = f"pypdfium2 {version('pypdfium2')}"
# Fewer non-whitespace characters than this means no usable text layer.
MIN_TEXT_CHARS = 200
MAX_PDF_BYTES = 64 * 1024 * 1024
BATCH_SIZE = 100
MAX_REPORTED_FAILURES = 30
_MEMBER_NAME = re.compile(r"^(\d{4}_[0-9A-Za-z_]+)_EN\.pdf$")
_NON_WHITESPACE = re.compile(r"\S")

Status = Literal["ok", "empty", "error"]


@dataclass(frozen=True, slots=True)
class Extraction:
    status: Status
    text: str | None
    page_count: int
    char_count: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Failure:
    source_path: str
    status: str
    detail: str


@dataclass(slots=True)
class YearStats:
    year: int
    archive_mb: float = 0.0
    downloaded: bool = False
    pdfs_in_archive: int = 0
    skipped_members: int = 0
    orphans: int = 0
    missing_pdfs: int = 0
    ok: int = 0
    empty: int = 0
    error: int = 0
    unchanged: int = 0
    pages: int = 0
    seconds: float = 0.0
    chars_per_page: list[float] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)

    @property
    def extracted(self) -> int:
        return self.ok + self.empty + self.error

    def summary(self) -> dict[str, object]:
        data = asdict(self)
        data.pop("chars_per_page")
        data["median_chars_per_page"] = (
            round(statistics.median(self.chars_per_page)) if self.chars_per_page else None
        )
        return data


@dataclass(slots=True)
class TextReport:
    run_id: int
    years: list[YearStats] = field(default_factory=list)

    def to_markdown(self) -> str:
        cols = ("year", "archive_mb", "downloaded", "pdfs_in_archive", "ok", "empty", "error",
                "unchanged", "missing_pdfs", "orphans", "pages", "seconds")  # fmt: skip
        lines = [f"Text extraction ({EXTRACTOR}), run {self.run_id}", ""]
        lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for y in self.years:
            row = [getattr(y, c) for c in cols]
            row[1] = f"{y.archive_mb:.0f}"
            row[-1] = f"{y.seconds:.1f}"
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        ok = sum(y.ok for y in self.years)
        done = sum(y.extracted for y in self.years)
        per_page = [c for y in self.years for c in y.chars_per_page]
        lines.append("")
        if done:
            lines.append(f"Clean extraction rate: {ok}/{done} = {ok / done:.1%}")
        if per_page:
            lines.append(f"Median characters per page: {statistics.median(per_page):,.0f}")
        failures = [f for y in self.years for f in y.failures]
        if failures:
            lines += ["", f"Failures ({len(failures)}):"]
            lines += [
                f"- `{f.source_path}`: {f.status}, {f.detail}"
                for f in failures[:MAX_REPORTED_FAILURES]
            ]
            if len(failures) > MAX_REPORTED_FAILURES:
                lines.append(
                    f"- ... and {len(failures) - MAX_REPORTED_FAILURES} more (see the run's stats)"
                )
        return "\n".join(lines)


# ---------- pure helpers ----------


def source_path_for(member_name: str) -> str | None:
    """Map an archive member like ``2022_1_246_257_EN.pdf`` to its judgment's source_path."""
    match = _MEMBER_NAME.match(Path(member_name).name)
    return match.group(1) if match else None


def extract_text(pdf: bytes) -> Extraction:
    """Extract text page by page; pages are joined with a form feed."""
    try:
        document = pdfium.PdfDocument(pdf)
    except pdfium.PdfiumError as exc:
        return Extraction("error", None, 0, 0, f"cannot open PDF: {exc}")
    try:
        pages: list[str] = []
        for page in document:
            textpage = page.get_textpage()
            try:
                pages.append(textpage.get_text_range())
            finally:
                textpage.close()
                page.close()
    except pdfium.PdfiumError as exc:
        return Extraction("error", None, len(document), 0, f"cannot read page text: {exc}")
    finally:
        document.close()
    text = "\f".join(p.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "") for p in pages)
    visible = len(_NON_WHITESPACE.findall(text))
    status: Status = "ok" if visible >= MIN_TEXT_CHARS else "empty"
    return Extraction(status, text if status == "ok" else None, len(pages), len(text))


def iter_archive_pdfs(path: Path, stats: YearStats) -> Iterator[tuple[str, bytes]]:
    """Yield (source_path, pdf_bytes) for each acceptable member, without unpacking to disk."""
    with tarfile.open(path, mode="r:") as archive:
        for member in archive:
            source_path = source_path_for(member.name)
            if not member.isfile() or source_path is None or member.size > MAX_PDF_BYTES:
                stats.skipped_members += 1
                continue
            handle = archive.extractfile(member)
            if handle is None:
                stats.skipped_members += 1
                continue
            stats.pdfs_in_archive += 1
            yield source_path, handle.read()


# ---------- database ----------


def _existing(
    conn: Connection, year_paths: Sequence[str]
) -> dict[str, tuple[int, str | None, str | None]]:
    """source_path -> (judgment_id, pdf_sha256, extractor) for the given paths."""
    rows = conn.execute(
        select(
            judgments.c.source_path,
            judgments.c.id,
            judgment_texts.c.pdf_sha256,
            judgment_texts.c.extractor,
        )
        .select_from(judgments.outerjoin(judgment_texts))
        .where(judgments.c.source_path.in_(year_paths))
    )
    return {r.source_path: (r.id, r.pdf_sha256, r.extractor) for r in rows}


def _upsert(conn: Connection, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    base = insert(judgment_texts).values(rows)
    keep = {"judgment_id", "first_run_id", "created_at", "updated_at"}
    upsert: Executable = base.on_conflict_do_update(
        index_elements=[judgment_texts.c.judgment_id],
        set_={
            **{c.name: base.excluded[c.name] for c in judgment_texts.columns if c.name not in keep},
            "updated_at": func.now(),
        },
    ).returning(literal_column("1"))
    conn.execute(upsert)


def _year_paths(conn: Connection, year: int) -> list[str]:
    return list(conn.scalars(select(judgments.c.source_path).where(judgments.c.year == year)))


def extract_year(engine: Engine, archive: CachedArchive, year: int, run_id: int) -> YearStats:
    stats = YearStats(year=year, archive_mb=archive.size_bytes / 1e6, downloaded=archive.downloaded)
    started = time.perf_counter()
    with engine.connect() as conn:
        year_paths = _year_paths(conn, year)
        known = _existing(conn, year_paths)
    seen: set[str] = set()
    batch: list[dict[str, object]] = []
    with engine.begin() as conn:
        record_source_file(conn, run_id, archive.key, archive.etag, archive.size_bytes)
        for source_path, pdf in iter_archive_pdfs(archive.path, stats):
            seen.add(source_path)
            if source_path not in known:
                # A judgment can be listed under another year (decision vs report year).
                known.update(_existing(conn, [source_path]))
            if source_path not in known:
                stats.orphans += 1
                continue
            judgment_id, old_sha, old_extractor = known[source_path]
            sha = hashlib.sha256(pdf).hexdigest()
            if old_sha == sha and old_extractor == EXTRACTOR:
                stats.unchanged += 1
                continue
            result = extract_text(pdf)
            setattr(stats, result.status, getattr(stats, result.status) + 1)
            stats.pages += result.page_count
            if result.status == "ok" and result.page_count:
                stats.chars_per_page.append(result.char_count / result.page_count)
            else:
                detail = (
                    result.error or f"{result.char_count} characters over {result.page_count} pages"
                )
                stats.failures.append(Failure(source_path, result.status, detail))
            batch.append(
                {
                    "judgment_id": judgment_id,
                    "status": result.status,
                    "page_count": result.page_count,
                    "char_count": result.char_count,
                    "text": result.text,
                    "pdf_sha256": sha,
                    "pdf_bytes": len(pdf),
                    "extractor": EXTRACTOR,
                    "error": result.error,
                    "first_run_id": run_id,
                    "last_changed_run_id": run_id,
                }
            )
            if len(batch) >= BATCH_SIZE:
                _upsert(conn, batch)
                batch = []
        _upsert(conn, batch)
    missing = sorted(p for p in year_paths if p not in seen)
    stats.missing_pdfs = len(missing)
    stats.failures += [Failure(p, "missing", "no PDF in the year's archive") for p in missing]
    stats.seconds = time.perf_counter() - started
    return stats


def ingest_text(
    engine: Engine,
    source: DatasetSource,
    years: Sequence[int],
    archive_dir: Path,
    download_concurrency: int = 3,
) -> TextReport:
    """Download each year's English archive (concurrently), then extract text year by year."""
    run_id = start_run(engine, STAGE, {"years": list(years), "extractor": EXTRACTOR})
    report = TextReport(run_id=run_id)
    try:

        def fetch(year: int) -> CachedArchive:
            return source.download_archive(
                DatasetSource.english_archive_key(year),
                archive_dir / f"year={year}" / "english.tar",
            )

        with ThreadPoolExecutor(max_workers=max(1, download_concurrency)) as pool:
            archives = list(pool.map(fetch, years))
        for year, archive in zip(years, archives, strict=True):
            report.years.append(extract_year(engine, archive, year, run_id))
            log_year("text", report.years[-1])
    except Exception as exc:
        finish_run(engine, run_id, "failed", [y.summary() for y in report.years], error=repr(exc))
        raise
    finish_run(engine, run_id, "succeeded", [y.summary() for y in report.years])
    return report
