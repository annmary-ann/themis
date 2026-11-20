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


def test_ingest_requires_a_stage() -> None:
    with pytest.raises(SystemExit):
        main(["ingest"])


def test_embeddings_stage_takes_years() -> None:
    from themis.cli import build_parser

    args = build_parser().parse_args(["ingest", "embeddings", "--years", "2022"])

    assert (args.stage, args.years) == ("embeddings", [2022])
