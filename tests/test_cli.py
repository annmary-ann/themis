import argparse

import pytest

from themis import __version__
from themis.cli import main, parse_years


def test_no_arguments_exits_cleanly() -> None:
    assert main([]) == 0


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])

    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("2022", [2022]),
        ("2015-2017", [2015, 2016, 2017]),
        ("2020,2015-2016, 2020", [2015, 2016, 2020]),
    ],
)
def test_parse_years(spec: str, expected: list[int]) -> None:
    assert parse_years(spec) == expected


@pytest.mark.parametrize("spec", ["", "2024-2015", "twenty", "2015-"])
def test_parse_years_rejects_bad_input(spec: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        parse_years(spec)


@pytest.fixture
def ingest_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], list[int] | None]]:
    calls: list[tuple[list[str], list[int] | None]] = []

    def fake(stages: list[str], years: list[int] | None) -> int:
        calls.append((stages, years))
        return 0

    monkeypatch.setattr("themis.cli._ingest", fake)
    return calls


def test_ingest_without_a_stage_runs_every_stage_in_order(
    ingest_calls: list[tuple[list[str], list[int] | None]],
) -> None:
    assert main(["ingest", "--years", "2022"]) == 0

    assert ingest_calls == [
        (["metadata", "text", "paragraphs", "references", "embeddings"], [2022])
    ]


def test_ingest_can_skip_stages(ingest_calls: list[tuple[list[str], list[int] | None]]) -> None:
    main(["ingest", "--skip", "embeddings", "--skip", "references"])

    assert ingest_calls == [(["metadata", "text", "paragraphs"], None)]


def test_one_stage_runs_alone(ingest_calls: list[tuple[list[str], list[int] | None]]) -> None:
    main(["ingest", "text", "--years", "2015-2016"])
    main(["ingest", "--years", "2022", "paragraphs"])

    assert ingest_calls == [(["text"], [2015, 2016]), (["paragraphs"], [2022])]


def test_unknown_stage_is_rejected() -> None:
    with pytest.raises(SystemExit):
        main(["ingest", "--skip", "everything"])


def test_embeddings_stage_takes_years() -> None:
    from themis.cli import build_parser

    args = build_parser().parse_args(["ingest", "embeddings", "--years", "2022"])

    assert (args.stage, args.years) == ("embeddings", [2022])
