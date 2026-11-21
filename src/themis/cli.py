"""Command-line entry point: ``themis``."""

import argparse
import sys
from collections.abc import Sequence

from themis import __version__
from themis.config import get_settings
from themis.ingest.pipeline import STAGES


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


STAGE_HELP = {
    "metadata": "Load judgment metadata into Postgres",
    "text": "Download PDF archives and extract judgment text (needs metadata)",
    "paragraphs": "Split extracted text into citable paragraphs (needs text)",
    "references": "Extract statute and case references (needs paragraphs)",
    "embeddings": "Embed paragraphs with the local model (needs paragraphs)",
}
YEARS_HELP = 'Years to process, e.g. "2022" or "2015-2024" (default: the configured corpus)'


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="themis",
        description="Legal research agent over Indian Supreme Court judgments.",
    )
    parser.add_argument("--version", action="version", version=f"themis {__version__}")
    commands = parser.add_subparsers(dest="command")

    ingest = commands.add_parser(
        "ingest",
        help="Build the corpus: every stage in order, or one stage",
        description="With no stage, run every stage in order: " + " -> ".join(STAGES) + ".",
    )
    # dest differs from the stages' own --years, which would otherwise overwrite it.
    ingest.add_argument("--years", dest="pipeline_years", type=parse_years, help=YEARS_HELP)
    ingest.add_argument(
        "--skip",
        action="append",
        choices=STAGES,
        default=[],
        metavar="STAGE",
        help="Leave a stage out (repeatable), e.g. --skip embeddings",
    )
    stages = ingest.add_subparsers(dest="stage", metavar="STAGE")
    for name in STAGES:
        stage = stages.add_parser(name, help=STAGE_HELP[name])
        stage.add_argument("--years", type=parse_years, default=None, help=YEARS_HELP)
    return parser


def _ingest(stage_names: list[str], years: list[int] | None) -> int:
    # Imported here so `themis --version` doesn't need the database driver.
    from themis.ingest.pipeline import build_stages, run_pipeline, write_report
    from themis.logs import configure_logging

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    chosen = years or list(settings.corpus_years)
    report = run_pipeline(build_stages(settings, stage_names), chosen)
    single = stage_names[0] if len(stage_names) == 1 else ""
    path = write_report(report, settings.reports_dir, suffix=single)
    print(report.to_markdown())
    print(f"Report written to {path}", file=sys.stderr)
    return 0 if report.succeeded else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest":
        if args.stage:
            return _ingest([args.stage], args.years or args.pipeline_years)
        return _ingest([s for s in STAGES if s not in args.skip], args.pipeline_years)
    parser.print_help(sys.stdout)
    return 0
