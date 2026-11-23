"""Build the grading pool for the retrieval eval (#16).

    python scripts/retrieval_pool.py [--depth 10] [--out .cache/retrieval/pool.jsonl]

For every query in evals/retrieval/queries.jsonl, the top ``--depth`` paragraphs of each
strategy (judgments in excluded-judgments.txt left out) plus a known-item query's seed
are written out once each, with the rank each strategy gave them. Paragraphs already
graded in judgments.jsonl are marked, so a re-run after a change only adds new work.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from themis.config import get_settings
from themis.db import make_engine
from themis.evals.retrieval import (
    find_paragraphs,
    load_excluded,
    load_judgments,
    load_paragraphs,
    load_queries,
)
from themis.retrieval.base import SearchFilters
from themis.retrieval.strategies import STRATEGIES, build_retriever

EVALS = Path("evals/retrieval")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path(".cache/retrieval/pool.jsonl"))
    args = parser.parse_args()

    queries = load_queries(EVALS / "queries.jsonl")
    graded = {(j.query_id, j.key) for j in load_judgments(EVALS / "judgments.jsonl")}
    excluded = load_excluded(EVALS / "excluded-judgments.txt")
    settings = get_settings()
    # query id -> paragraph id -> {strategy: rank}
    ranks: dict[str, dict[int, dict[str, int]]] = {q.id: {} for q in queries}
    with make_engine(settings).connect() as conn:
        for name in STRATEGIES:
            retriever = build_retriever(name, settings)
            for query in queries:
                filters = SearchFilters(query.year_from, query.year_to)
                hits = retriever.search(conn, query.text, filters, args.depth + 15)
                stored = load_paragraphs(conn, (h.paragraph_id for h in hits))
                kept = [h for h in hits if stored[h.paragraph_id].key.source_path not in excluded]
                for rank, hit in enumerate(kept[: args.depth], start=1):
                    ranks[query.id].setdefault(hit.paragraph_id, {})[name] = rank
            print(f"pooled {name}", flush=True)
        seeds = find_paragraphs(conn, (q.seed for q in queries if q.seed))
        for query in queries:
            if query.seed:
                ranks[query.id].setdefault(seeds[query.seed], {})
        stored = load_paragraphs(conn, (pid for per in ranks.values() for pid in per))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for query in queries:
            for paragraph_id, by_strategy in ranks[query.id].items():
                p = stored[paragraph_id]
                row = {
                    "query_id": query.id,
                    "query": query.text,
                    "seed": p.key == query.seed,
                    "graded": (query.id, p.key) in graded,
                    "ranks": by_strategy,
                    "source_path": p.key.source_path,
                    "ordinal": p.key.ordinal,
                    "label": p.label,
                    "opinion_label": p.opinion_label,
                    "content_sha": p.content_sha,
                    "title": p.title,
                    "text": p.text,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows += 1
    print(f"{rows} pooled paragraphs for {len(queries)} queries -> {args.out}")


if __name__ == "__main__":
    main()
