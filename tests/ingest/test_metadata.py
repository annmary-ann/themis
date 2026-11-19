from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from themis.ingest.metadata import (
    MetadataReport,
    YearStats,
    deduplicate,
    parse_decision_date,
    parse_rows,
    parse_scraped_at,
    read_parquet_rows,
    record_year,
    split_list,
)

FIXTURE = Path(__file__).parent.parent / "fixtures" / "metadata_2024_sample.parquet"


@pytest.fixture
def rows() -> list[dict[str, object]]:
    return read_parquet_rows(FIXTURE.read_bytes())


def test_fixture_rows_parse_with_counts(rows: list[dict[str, object]]) -> None:
    stats = YearStats(year=2024)

    records = parse_rows(rows, 2024, stats)

    assert stats.rows_read == 8
    assert stats.skipped_no_path == 1
    assert stats.invalid_dates == 1
    assert stats.missing_neutral_citation == 2
    assert len(records) == 7


def test_duplicates_keep_the_most_recently_scraped(rows: list[dict[str, object]]) -> None:
    stats = YearStats(year=2024)

    records = deduplicate(parse_rows(rows, 2024, stats), stats)

    by_path = {r.source_path: r for r in records}
    assert stats.duplicates_dropped == 2
    assert len(by_path) == 5
    assert by_path["2024_10_108_125"].title != "OLDER COPY"


def test_record_fields_are_normalised(rows: list[dict[str, object]]) -> None:
    records = {r.source_path: r for r in parse_rows(rows, 2024, YearStats(year=2024))}

    bench = records["2024_3_1009_1013"]
    assert bench.bench == ("HIMA KOHLI", "AHSANUDDIN AMANULLAH")
    assert bench.languages == ("ENG", "MAR", "NEP", "PUN")
    assert bench.decision_date == date(2024, 3, 12)

    assert records["2024_3_421_437"].title == "A versus B"
    assert records["2024_12_708_718"].headnote is not None
    assert records["2024_12_708_718"].neutral_citation is None
    assert records["2024_12_708_718"].languages == ()
    assert records["2024_10_384_392"].decision_date is None
    assert "raw_html" not in records["2024_10_108_125"].raw


def test_record_hash_ignores_scrape_time_but_not_content(rows: list[dict[str, object]]) -> None:
    stats = YearStats(year=2024)
    records = parse_rows(rows, 2024, stats)
    newer, older = records[0], records[6]  # same path; older copy has a different title

    assert newer.source_path == older.source_path
    assert newer.record_hash != older.record_hash

    rescraped = parse_rows([{**rows[0], "scraped_at": "2030-01-01T00:00:00"}], 2024, stats)[0]
    assert rescraped.record_hash == newer.record_hash


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("13-05-2020", date(2020, 5, 13)),
        (" 01-01-2015 ", date(2015, 1, 1)),
        ("31-02-2020", None),
        ("2020-05-13", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_decision_date(value: str | None, expected: date | None) -> None:
    assert parse_decision_date(value) == expected


def test_parse_scraped_at_assumes_utc_when_naive() -> None:
    assert parse_scraped_at("2025-06-12T21:53:32") == datetime(2025, 6, 12, 21, 53, 32, tzinfo=UTC)
    assert parse_scraped_at("not a date") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("A, B ,C", ("A", "B", "C")),
        ("ENG", ("ENG",)),
        (",, ", ()),
        (None, ()),
    ],
)
def test_split_list(value: str | None, expected: tuple[str, ...]) -> None:
    assert split_list(value) == expected


def test_report_markdown_has_a_totals_row() -> None:
    report = MetadataReport(
        run_id=7,
        years=[YearStats(year=2022, rows_read=3, inserted=3), YearStats(year=2023, rows_read=2)],
        total_in_database=3,
    )

    text = report.to_markdown()

    assert "run 7" in text
    assert "| total | 5 |" in text
    assert "Judgments in database: 3" in text


def test_copies_listed_in_two_yearly_files_are_identical(rows: list[dict[str, object]]) -> None:
    # Real case: 2016_9_771_799 is decided in 2015, reported in 2016, and listed in both
    # files with year=2016. Only the scrape time differs between the copies.
    row = {**rows[0], "year": "2016"}
    in_2015_file = parse_rows([{**row, "scraped_at": "2025-10-22T07:24:34"}], 2015, YearStats(2015))
    in_2016_file = parse_rows([{**row, "scraped_at": "2025-06-13T21:54:16"}], 2016, YearStats(2016))

    assert in_2015_file[0].year == in_2016_file[0].year == 2016
    assert in_2015_file[0].record_hash == in_2016_file[0].record_hash


@pytest.mark.parametrize(
    ("value", "expected"), [("2019", 2019), ("", 2024), (None, 2024), ("x", 2024)]
)
def test_record_year_falls_back_to_the_file_year(value: str | None, expected: int) -> None:
    assert record_year({"year": value}, 2024) == expected
