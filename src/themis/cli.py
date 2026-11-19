"""Command-line entry point: ``themis``.

Subcommands (ingest, eval, serve) are added by later milestones.
"""

import argparse
from collections.abc import Sequence

from themis import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="themis",
        description="Legal research agent over Indian Supreme Court judgments.",
    )
    parser.add_argument("--version", action="version", version=f"themis {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    build_parser().parse_args(argv)
    return 0
