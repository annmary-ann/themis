"""Command-line entry point: ``themis``."""

import argparse
import sys
from collections.abc import Sequence

from themis import __version__
from themis.config import get_settings


def parse_years(spec: str) -> list[int]:
    """Parse "2022", "2015-2024" or "2015,2017,2020-2022" into a sorted list of years."""
    years: set[int] = set()
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        start_text, sep, end_text = part.partition("-")
        try:
            start = int(start_text)
            end = int(end_text) if sep else start
        except ValueError:
            msg = f"invalid year or range: {part!r}"
            raise argparse.ArgumentTypeError(msg) from None
        if start > end:
            msg = f"range starts after it ends: {part!r}"
            raise argparse.ArgumentTypeError(msg)
        years.update(range(start, end + 1))
    if not years:
        msg = "no years given"
        raise argparse.ArgumentTypeError(msg)
    return sorted(years)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="themis",
        description="Legal research agent over Indian Supreme Court judgments.",
    )
    parser.add_argument("--version", action="version", version=f"themis {__version__}")
    commands = parser.add_subparsers(dest="command")

    ingest = commands.add_parser("ingest", help="Run pipeline stages")
    stages = ingest.add_subparsers(dest="stage", required=True)
    metadata = stages.add_parser("metadata", help="Load judgment metadata into Postgres")
    metadata.add_argument(
        "--years",
        type=parse_years,
        default=None,
        help='Years to ingest, e.g. "2022" or "2015-2024" (default: the configured corpus)',
    )
    text = stages.add_parser("text", help="Download PDF archives and extract judgment text")
    text.add_argument(
        "--years",
        type=parse_years,
        default=None,
        help="Years to process (default: the configured corpus); run metadata first",
    )
    paras = stages.add_parser("paragraphs", help="Split extracted text into citable paragraphs")
    paras.add_argument(
        "--years",
        type=parse_years,
        default=None,
        help="Years to process (default: the configured corpus); run text first",
    )
    return parser


def _ingest_metadata(years: list[int] | None) -> int:
    # Imported here so `themis --version` doesn't need the database driver.
    from themis.db import make_engine
    from themis.ingest.metadata import ingest_metadata
    from themis.ingest.source import DatasetSource

    settings = get_settings()
    with DatasetSource.from_settings(settings) as source:
        report = ingest_metadata(
            make_engine(settings), source, years or list(settings.corpus_years)
        )
    print(report.to_markdown())
    return 0


def _ingest_text(years: list[int] | None) -> int:
    from themis.db import make_engine
    from themis.ingest.source import DatasetSource
    from themis.ingest.text import ingest_text

    settings = get_settings()
    with DatasetSource.from_settings(settings) as source:
        report = ingest_text(
            make_engine(settings),
            source,
            years or list(settings.corpus_years),
            settings.data_dir / "archives",
            settings.download_concurrency,
        )
    print(report.to_markdown())
    return 0


def _ingest_paragraphs(years: list[int] | None) -> int:
    from themis.db import make_engine
    from themis.ingest.split import ingest_paragraphs

    settings = get_settings()
    report = ingest_paragraphs(make_engine(settings), years or list(settings.corpus_years))
    print(report.to_markdown())
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest" and args.stage == "metadata":
        return _ingest_metadata(args.years)
    if args.command == "ingest" and args.stage == "text":
        return _ingest_text(args.years)
    if args.command == "ingest" and args.stage == "paragraphs":
        return _ingest_paragraphs(args.years)
    if args.command is None:
        parser.print_help(sys.stdout)
    return 0
