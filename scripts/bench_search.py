"""Search latency: p50 / p95 / max over a fixed query set.

    uv run poe bench-search                      # full-text, in Docker against the dev database
    uv run poe bench-search --strategy hybrid    # or vector; loads the embedding model
    python scripts/bench_search.py [QUERIES] [--repeat 5] [--strategy NAME]

Each query runs once to warm caches, then ``--repeat`` times; every timed run counts.
Timing covers what a caller waits for on a connection that is already open: query
analysis and every match level for full-text, embedding the query for vector, both for
hybrid. Loading the model is not timed.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from sqlalchemy import func, select

from themis.config import get_settings
from themis.db import make_engine
from themis.references.filters import StatuteFilter
from themis.retrieval.base import SearchFilters
from themis.retrieval.strategies import STRATEGIES, build_retriever
from themis.storage.tables import judgments, paragraphs


def parse(line: str) -> tuple[str, SearchFilters]:
    query, _, spec = line.partition(" ||")
    options = dict(part.strip().split("=", 1) for part in spec.split(",") if "=" in part)
    years = options.get("years")
    year_from = year_to = None
    if years:
        start, _, end = years.partition("-")
        year_from, year_to = int(start), int(end or start)
    statute = None
    if "statute" in options:
        statute = StatuteFilter(options["statute"], options.get("section"))
    judges = (options["judge"],) if "judge" in options else ()
    return query.strip(), SearchFilters(year_from, year_to, judges, statute)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = max(0, round(q * len(ordered)) - 1)
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="?", default="evals/search-latency-queries.txt")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--strategy", choices=STRATEGIES, default="fulltext")
    args = parser.parse_args()

    lines = [
        line
        for line in Path(args.queries).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    settings = get_settings()
    retriever = build_retriever(args.strategy, settings)
    engine = make_engine(settings)
    timings: list[float] = []
    slowest: list[tuple[float, str, int]] = []
    with engine.connect() as conn:
        corpus = conn.execute(
            select(func.count(), func.count(func.distinct(judgments.c.year)))
            .select_from(paragraphs.join(judgments))
            .where(paragraphs.c.kind != "preamble")
        ).one()
        for line in lines:
            query, filters = parse(line)
            hits = retriever.search(conn, query, filters, args.limit)  # warm-up
            runs = []
            for _ in range(args.repeat):
                started = time.perf_counter()
                retriever.search(conn, query, filters, args.limit)
                runs.append((time.perf_counter() - started) * 1000)
            timings += runs
            slowest.append((max(runs), line, len(hits)))
    print(f"Strategy: {args.strategy}")
    print(f"Corpus: {corpus[0]:,} court paragraphs from {corpus[1]} years")
    runs_total = len(timings)
    print(f"{len(lines)} queries x {args.repeat} runs = {runs_total} searches, limit {args.limit}")
    print(
        f"p50 {statistics.median(timings):.1f} ms, p95 {percentile(timings, 0.95):.1f} ms, "
        f"max {max(timings):.1f} ms"
    )
    print("Slowest queries:")
    for ms, line, n in sorted(slowest, reverse=True)[:5]:
        print(f"  {ms:6.1f} ms  {n:>2} hits  {line}")


if __name__ == "__main__":
    main()
