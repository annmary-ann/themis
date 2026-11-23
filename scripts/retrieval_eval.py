"""Retrieval eval (#16): score every strategy on the graded queries.

    uv run poe eval-retrieval                # in Docker against the dev database
    python scripts/retrieval_eval.py [--out docs/results-retrieval.md] [--strategy NAME ...]

Each query runs once per strategy after one warm-up query. Latency is what a caller
waits for on an open connection, with models already loaded. Paragraphs from
evals/retrieval/excluded-judgments.txt are dropped from rankings before scoring.
Unjudged paragraphs count as not relevant; the Judged@20 column shows how much of each
top 20 was graded. Labels whose paragraph changed since grading stop the run.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from themis.config import get_settings
from themis.db import make_engine
from themis.evals.retrieval import (
    QueryScore,
    Summary,
    grades_by_query,
    load_excluded,
    load_judgments,
    load_paragraphs,
    load_queries,
    paired_bootstrap,
    score_query,
    stale_labels,
    summarize,
)
from themis.retrieval.base import SearchFilters
from themis.retrieval.strategies import STRATEGIES, build_retriever

EVALS = Path("evals/retrieval")
DEPTH = 20
HEADER = (
    "| {} | Queries | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 | Judged@20 "
    "| p50 ms | p95 ms |"
)


def table(rows: Sequence[Summary], first: str = "Strategy") -> list[str]:
    lines = [HEADER.format(first), "|---|---|---|---|---|---|---|---|---|---|"]
    for s in rows:
        lines.append(
            f"| {s.strategy} | {s.queries} | {s.recall_5:.3f} | {s.recall_10:.3f} "
            f"| {s.recall_20:.3f} | {s.mrr:.3f} "
            f"| {s.ndcg_10:.3f} | {s.judged_20:.2f} | {s.p50_ms:.0f} | {s.p95_ms:.0f} |"
        )
    return lines


def breakdown(scores: dict[str, list[QueryScore]], field: str) -> list[str]:
    lines: list[str] = []
    groups = sorted({getattr(s.query, field) for per in scores.values() for s in per})
    for group in groups:
        rows = [
            summarize(name, [s for s in per if getattr(s.query, field) == group])
            for name, per in scores.items()
        ]
        lines += ["", f"**{field.capitalize()}: {group}**", "", *table(rows)]
    return lines


def comparisons(scores: dict[str, list[QueryScore]]) -> list[str]:
    """Paired differences against the best strategy by nDCG@10, with bootstrap intervals."""
    best = max(scores, key=lambda name: summarize(name, scores[name]).ndcg_10)
    lines = [
        f"Differences from {best} over the same queries (mean, 95% bootstrap interval; "
        "an interval containing 0 is not a reliable difference):",
        "",
        "| Strategy | nDCG@10 | Recall@10 | MRR |",
        "|---|---|---|---|",
    ]
    for name, per in scores.items():
        if name == best:
            continue
        cells = []
        for field in ("ndcg_10", "recall_10", "rr"):
            mean, low, high = paired_bootstrap(
                [getattr(s, field) for s in per], [getattr(s, field) for s in scores[best]]
            )
            cells.append(f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", nargs="*", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    queries = load_queries(EVALS / "queries.jsonl")
    labels = load_judgments(EVALS / "judgments.jsonl")
    gold = grades_by_query(labels)
    excluded = load_excluded(EVALS / "excluded-judgments.txt")
    missing = [q.id for q in queries if not any(g >= 1 for g in gold.get(q.id, {}).values())]
    if missing:
        raise SystemExit(f"queries without a relevant paragraph: {', '.join(missing)}")
    settings = get_settings()
    scores: dict[str, list[QueryScore]] = {}
    with make_engine(settings).connect() as conn:
        stale = stale_labels(conn, labels)
        if stale:
            shown = ", ".join(f"{j.query_id}:{j.key.source_path}#{j.key.ordinal}" for j in stale)
            raise SystemExit(f"{len(stale)} labels point at changed paragraphs: {shown[:500]}")
        for name in args.strategy:
            retriever = build_retriever(name, settings)
            retriever.search(conn, queries[0].text, SearchFilters(2022, 2022), DEPTH)  # warm-up
            per_query = []
            for query in queries:
                filters = SearchFilters(query.year_from, query.year_to)
                started = time.perf_counter()
                hits = retriever.search(conn, query.text, filters, DEPTH + 15)
                seconds = time.perf_counter() - started
                stored = load_paragraphs(conn, (h.paragraph_id for h in hits))
                keys = [stored[h.paragraph_id].key for h in hits]
                ranked = [k for k in keys if k.source_path not in excluded][:DEPTH]
                per_query.append(score_query(query, ranked, gold.get(query.id, {}), seconds))
            scores[name] = per_query
            print(f"scored {name}", flush=True)

    reviewed = sum(1 for j in labels if j.reviewed)
    relevant = sum(1 for j in labels if j.grade >= 1)
    lines = [
        f"{len(queries)} queries, {len(labels)} graded paragraphs ({relevant} relevant), "
        f"{reviewed} of them reviewed by a person. Top {DEPTH} per query, 2022 corpus.",
        "",
        *table([summarize(name, per) for name, per in scores.items()]),
        "",
        *comparisons(scores),
        *breakdown(scores, "kind"),
        *breakdown(scores, "audience"),
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
