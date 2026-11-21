"""Run the ingest stages in order and write one report for the whole run.

    themis ingest --years 2015-2024              every stage, in order
    themis ingest --years 2022 --skip embeddings  all but the slow one
    themis ingest text --years 2022              a single stage

Each stage reads what the one before it wrote, so if a stage fails the later ones are
skipped rather than run on stale or partial input. Every stage is idempotent (it skips
work that's already done), so re-running after a failure picks up where it stopped.

The report (``reports/ingest-<date>.md``) has one summary row per stage (status, time,
headline counts, failures) followed by each stage's own detailed report. Progress and
stage boundaries are logged as structured events (see ``themis.logs``).
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

from themis.config import Settings

log = logging.getLogger(__name__)

STAGES = ("metadata", "text", "paragraphs", "references", "embeddings")
Status = Literal["succeeded", "failed", "skipped"]


@dataclass(slots=True)
class StageOutput:
    """What every stage reports back, whatever its own report looks like."""

    run_id: int | None
    counts: dict[str, int | float]  # headline numbers for the summary table
    failures: int  # items the stage could not process (0 when everything worked)
    markdown: str  # the stage's detailed report


StageFn = Callable[[Sequence[int]], StageOutput]


@dataclass(slots=True)
class StageResult:
    name: str
    status: Status
    seconds: float = 0.0
    output: StageOutput | None = None
    error: str | None = None


@dataclass(slots=True)
class PipelineReport:
    years: list[int]
    started_at: datetime
    stages: list[StageResult] = field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return all(s.status != "failed" for s in self.stages)

    @property
    def seconds(self) -> float:
        return sum(s.seconds for s in self.stages)

    def to_markdown(self) -> str:
        years = _years_label(self.years)
        outcome = "succeeded" if self.succeeded else "FAILED"
        lines = [
            f"# Ingest report, {self.started_at:%Y-%m-%d %H:%M}",
            "",
            f"Years {years}. Run {outcome} in {_duration(self.seconds)}.",
            "",
            "| Stage | Status | Time | Run | Counts | Failures |",
            "|---|---|---|---|---|---|",
        ]
        for s in self.stages:
            out = s.output
            counts = ", ".join(f"{k} {_number(v)}" for k, v in out.counts.items()) if out else ""
            run = str(out.run_id) if out and out.run_id is not None else ""
            failures = str(out.failures) if out else ""
            time_ = _duration(s.seconds) if s.status != "skipped" else ""
            lines.append(f"| {s.name} | {s.status} | {time_} | {run} | {counts} | {failures} |")
        for s in self.stages:
            if s.error:
                lines += ["", f"## {s.name}: failed", "", "```", s.error.rstrip(), "```"]
            elif s.output:
                lines += ["", f"## {s.name}", "", s.output.markdown]
        return "\n".join(lines) + "\n"


def _years_label(years: Sequence[int]) -> str:
    if not years:
        return "none"
    if list(years) == list(range(years[0], years[-1] + 1)) and len(years) > 1:
        return f"{years[0]}-{years[-1]}"
    return ", ".join(str(y) for y in years)


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, secs = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min {secs} s"


def _number(value: float) -> str:
    return f"{value:,}" if isinstance(value, int) else f"{value:,.1f}"


def run_pipeline(stages: Sequence[tuple[str, StageFn]], years: Sequence[int]) -> PipelineReport:
    """Run ``stages`` in order; after a failure, the remaining stages are skipped."""
    report = PipelineReport(years=list(years), started_at=datetime.now())
    log.info("pipeline_started", extra={"stages": [n for n, _ in stages], "years": list(years)})
    failed = False
    for name, run in stages:
        if failed:
            report.stages.append(StageResult(name, "skipped", error=None))
            log.warning("stage_skipped", extra={"stage": name, "reason": "an earlier stage failed"})
            continue
        log.info("stage_started", extra={"stage": name})
        started = time.perf_counter()
        try:
            output = run(years)
        except Exception as exc:
            seconds = time.perf_counter() - started
            report.stages.append(StageResult(name, "failed", seconds, error=traceback.format_exc()))
            failure = {"stage": name, "seconds": round(seconds, 1), "error": repr(exc)}
            log.exception("stage_failed", extra=failure)
            failed = True
            continue
        seconds = time.perf_counter() - started
        report.stages.append(StageResult(name, "succeeded", seconds, output))
        finished = {
            "stage": name,
            "seconds": round(seconds, 1),
            "run_id": output.run_id,
            "failures": output.failures,
            **output.counts,
        }
        log.info("stage_finished", extra=finished)
    log.info(
        "pipeline_finished",
        extra={"succeeded": report.succeeded, "seconds": round(report.seconds, 1)},
    )
    return report


def write_report(report: PipelineReport, directory: Path, suffix: str = "") -> Path:
    """Write ``ingest-<date>[-suffix].md``, numbering it if one already exists that day."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"ingest-{report.started_at:%Y-%m-%d}" + (f"-{suffix}" if suffix else "")
    path = directory / f"{stem}.md"
    n = 2
    while path.exists():
        path = directory / f"{stem}-{n}.md"
        n += 1
    path.write_text(report.to_markdown(), encoding="utf-8", newline="\n")
    log.info("report_written", extra={"path": str(path)})
    return path


# ---------- the real stages ----------


def build_stages(settings: Settings, names: Sequence[str]) -> list[tuple[str, StageFn]]:
    """Adapters from each stage's own function and report to ``StageOutput``.

    Imports and expensive setup (database driver, HTTP client, embedding model) happen
    only when a stage actually runs.
    """
    from themis.db import make_engine

    engine = make_engine(settings)

    def metadata(years: Sequence[int]) -> StageOutput:
        from themis.ingest.metadata import ingest_metadata
        from themis.ingest.source import DatasetSource

        with DatasetSource.from_settings(settings) as source:
            r = ingest_metadata(engine, source, years)
        t = r.totals()
        counts: dict[str, int | float] = {
            "rows": t.rows_read,
            "inserted": t.inserted,
            "updated": t.updated,
            "unchanged": t.unchanged,
        }
        return StageOutput(r.run_id, counts, 0, r.to_markdown())

    def text(years: Sequence[int]) -> StageOutput:
        from themis.ingest.source import DatasetSource
        from themis.ingest.text import ingest_text

        with DatasetSource.from_settings(settings) as source:
            r = ingest_text(
                engine, source, years, settings.data_dir / "archives", settings.download_concurrency
            )
        ys = r.years
        counts: dict[str, int | float] = {
            "ok": sum(y.ok for y in ys),
            "empty": sum(y.empty for y in ys),
            "errors": sum(y.error for y in ys),
            "unchanged": sum(y.unchanged for y in ys),
        }
        failures = sum(y.error + y.empty + y.missing_pdfs for y in ys)
        return StageOutput(r.run_id, counts, failures, r.to_markdown())

    def paragraphs(years: Sequence[int]) -> StageOutput:
        from themis.ingest.split import ingest_paragraphs

        r = ingest_paragraphs(engine, years)
        ys = r.years
        counts: dict[str, int | float] = {
            "split": sum(y.split for y in ys),
            "unchanged": sum(y.unchanged for y in ys),
            "paragraphs": sum(y.paragraphs for y in ys),
            "with warnings": sum(y.with_warnings for y in ys),
        }
        return StageOutput(r.run_id, counts, 0, r.to_markdown())

    def references(years: Sequence[int]) -> StageOutput:
        from themis.ingest.references import ingest_references

        r = ingest_references(engine, years)
        ys = r.years
        counts: dict[str, int | float] = {
            "extracted": sum(y.extracted for y in ys),
            "unchanged": sum(y.unchanged for y in ys),
            "provisions": sum(y.provisions for y in ys),
            "citations": sum(y.citations for y in ys),
            "linked": r.linked,
        }
        return StageOutput(r.run_id, counts, 0, r.to_markdown())

    def embeddings(years: Sequence[int]) -> StageOutput:
        from themis.embedding.local import LocalEmbedder
        from themis.ingest.embed import embed_paragraphs

        embedder = LocalEmbedder(
            settings.embedding_model,
            settings.data_dir / "models",
            batch_size=settings.embedding_batch_size,
            threads=settings.embedding_threads,
        )
        r = embed_paragraphs(engine, embedder, years, progress=_progress_logger())
        counts: dict[str, int | float] = {
            "embedded": r.embedded,
            "already embedded": r.already_embedded,
            "vectors": r.windows,
            "texts/s": round(r.texts_per_second, 1),
        }
        return StageOutput(r.run_id, counts, 0, r.to_markdown())

    available: dict[str, StageFn] = {
        "metadata": metadata,
        "text": text,
        "paragraphs": paragraphs,
        "references": references,
        "embeddings": embeddings,
    }
    return [(name, available[name]) for name in names]


_PROGRESS_EVERY = 30.0  # seconds between embedding progress events


def _progress_logger() -> Callable[[int, int, float], None]:
    last = 0.0

    def report(done: int, total: int, seconds: float) -> None:
        nonlocal last
        if done < total and seconds - last < _PROGRESS_EVERY:
            return
        last = seconds
        rate = done / seconds if seconds else 0.0
        left = round((total - done) / rate / 60, 1) if rate else None
        log.info(
            "embedding_progress",
            extra={
                "done": done,
                "total": total,
                "per_second": round(rate, 1),
                "minutes_left": left,
            },
        )

    return report
