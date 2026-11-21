import json
import logging

import pytest

from themis.logs import configure_logging


@pytest.fixture(autouse=True)
def reset_logging() -> object:
    yield None
    logging.getLogger("themis").handlers.clear()


def test_json_lines_carry_the_event_and_its_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")

    logging.getLogger("themis.pipeline").info(
        "stage_finished", extra={"stage": "text", "seconds": 1.5}
    )
    record = json.loads(capsys.readouterr().err)

    assert record["event"] == "stage_finished"
    assert record["logger"] == "themis.pipeline"
    assert (record["stage"], record["seconds"], record["level"]) == ("text", 1.5, "INFO")
    assert record["ts"].endswith("+00:00")


def test_text_lines_are_readable(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "text")

    logging.getLogger("themis.pipeline").info("stage_started", extra={"stage": "text"})

    assert capsys.readouterr().err.rstrip().endswith("themis.pipeline stage_started stage=text")


def test_level_filters_and_stdout_stays_clean(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING", "json")

    logging.getLogger("themis.x").info("hidden")
    logging.getLogger("themis.x").warning("shown")
    out = capsys.readouterr()

    assert out.out == ""
    assert [json.loads(line)["event"] for line in out.err.splitlines()] == ["shown"]


def test_exceptions_are_included(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", "json")

    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("themis.x").exception("stage_failed")

    assert "ValueError: boom" in json.loads(capsys.readouterr().err)["exception"]
