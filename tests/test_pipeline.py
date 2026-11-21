from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import pytest

from themis.ingest.pipeline import (
    PipelineReport,
    StageFn,
    StageOutput,
    run_pipeline,
    write_report,
)


def stage(name: str, calls: list[str], failures: int = 0) -> tuple[str, StageFn]:
    def run(years: Sequence[int]) -> StageOutput:
        calls.append(name)
        return StageOutput(
            run_id=len(calls), counts={"done": len(years), "rate": 2.5},
            failures=failures, markdown=f"{name} details",
        )  # fmt: skip

    return name, run


def broken(name: str, calls: list[str]) -> tuple[str, StageFn]:
    def run(_years: Sequence[int]) -> StageOutput:
        calls.append(name)
        msg = "archive download failed"
        raise RuntimeError(msg)

    return name, run


def test_stages_run_in_order_and_are_summarised() -> None:
    calls: list[str] = []

    report = run_pipeline([stage("a", calls), stage("b", calls, failures=3)], [2021, 2022])
    text = report.to_markdown()

    assert calls == ["a", "b"]
    assert report.succeeded
    assert [s.status for s in report.stages] == ["succeeded", "succeeded"]
    assert "Years 2021-2022. Run succeeded" in text
    assert "| b | succeeded |" in text
    assert "done 2, rate 2.5 | 3 |" in text
    assert "## a\n\na details" in text


def test_a_failure_skips_the_later_stages() -> None:
    calls: list[str] = []

    report = run_pipeline(
        [stage("metadata", calls), broken("text", calls), stage("paragraphs", calls)], [2022]
    )
    text = report.to_markdown()

    assert calls == ["metadata", "text"]
    assert not report.succeeded
    assert [s.status for s in report.stages] == ["succeeded", "failed", "skipped"]
    assert "Run FAILED" in text
    assert "## text: failed" in text
    assert "RuntimeError: archive download failed" in text
    assert "| paragraphs | skipped |" in text


def test_report_is_written_once_per_name_per_day(tmp_path: Path) -> None:
    report = PipelineReport(years=[2022], started_at=datetime(2026, 11, 21, 9, 30))

    first = write_report(report, tmp_path / "reports")
    second = write_report(report, tmp_path / "reports")
    single = write_report(report, tmp_path / "reports", suffix="text")

    assert [p.name for p in (first, second, single)] == [
        "ingest-2026-11-21.md",
        "ingest-2026-11-21-2.md",
        "ingest-2026-11-21-text.md",
    ]
    assert first.read_text(encoding="utf-8").startswith("# Ingest report, 2026-11-21 09:30")


@pytest.mark.parametrize(
    ("years", "label"),
    [([2022], "2022"), ([2015, 2016, 2017], "2015-2017"), ([2015, 2020], "2015, 2020")],
)
def test_years_label(years: list[int], label: str) -> None:
    report = PipelineReport(years=years, started_at=datetime(2026, 11, 21))

    assert f"Years {label}." in report.to_markdown()


def test_long_durations_are_readable() -> None:
    calls: list[str] = []
    report = run_pipeline([stage("a", calls)], [2022])
    report.stages[0].seconds = 5805

    assert "| a | succeeded | 1 h 36 min |" in report.to_markdown()
