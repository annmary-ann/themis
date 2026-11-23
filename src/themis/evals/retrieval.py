"""Retrieval eval (#16): graded gold paragraphs per query, and the metrics over them.

Gold labels live in ``evals/retrieval/``:

- ``queries.jsonl``: one query per line, with its audience (ADR-0005) and kind. A
  ``known-item`` query was written from one seeded paragraph before any search ran; a
  ``topic`` query's gold comes only from grading the pooled results of every strategy.
- ``judgments.jsonl``: one graded paragraph per line: 2 answers the query, 1 is relevant
  but partial, 0 was judged and isn't relevant. Unjudged paragraphs count as 0.

Paragraphs are keyed by judgment path and ordinal, not database id, so labels survive a
rebuild. Each label also carries the start of the paragraph's content hash. If a later
splitter changes the paragraph, the label is reported as stale instead of being
silently scored against different text.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sqlalchemy import Connection, select

from themis.storage.tables import judgments, paragraphs

Audience = Literal["general", "student", "practitioner"]
Kind = Literal["topic", "known-item"]
RELEVANT = 1  # grades at or above this count as relevant for recall and MRR
HASH_PREFIX = 12


@dataclass(frozen=True, slots=True)
class ParagraphKey:
    source_path: str
    ordinal: int


@dataclass(frozen=True, slots=True)
class Query:
    id: str
    text: str
    audience: Audience
    kind: Kind
    year_from: int = 2022
    year_to: int = 2022
    seed: ParagraphKey | None = None  # the paragraph a known-item query was written from


@dataclass(frozen=True, slots=True)
class Judgment:
    query_id: str
    key: ParagraphKey
    content_sha: str  # first HASH_PREFIX hex digits of the paragraph's content hash
    grade: int
    label: str | None = None  # citation label, for people reading the file
    reason: str = ""
    reviewed: bool = False


def load_queries(path: Path) -> list[Query]:
    queries = []
    for row in _rows(path):
        seed = row.get("seed")
        queries.append(
            Query(
                id=row["id"],
                text=row["query"],
                audience=row["audience"],
                kind=row["kind"],
                year_from=row.get("year_from", 2022),
                year_to=row.get("year_to", 2022),
                seed=ParagraphKey(seed["source_path"], seed["ordinal"]) if seed else None,
            )
        )
    ids = [q.id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate query ids in {path}")
    return queries


def load_judgments(path: Path) -> list[Judgment]:
    return [
        Judgment(
            query_id=row["query_id"],
            key=ParagraphKey(row["source_path"], row["ordinal"]),
            content_sha=row["content_sha"],
            grade=row["grade"],
            label=row.get("label"),
            reason=row.get("reason", ""),
            reviewed=row.get("reviewed", False),
        )
        for row in _rows(path)
    ]


def _rows(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


def grades_by_query(judgments: Iterable[Judgment]) -> dict[str, dict[ParagraphKey, int]]:
    grades: dict[str, dict[ParagraphKey, int]] = {}
    for j in judgments:
        per_query = grades.setdefault(j.query_id, {})
        if j.key in per_query and per_query[j.key] != j.grade:
            raise ValueError(f"{j.query_id}: conflicting grades for {j.key}")
        per_query[j.key] = j.grade
    return grades


# ---------- metrics (ranked keys against graded gold) ----------


def recall_at(ranked: Sequence[ParagraphKey], gold: dict[ParagraphKey, int], k: int) -> float:
    relevant = {key for key, grade in gold.items() if grade >= RELEVANT}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: Sequence[ParagraphKey], gold: dict[ParagraphKey, int]) -> float:
    for rank, key in enumerate(ranked, start=1):
        if gold.get(key, 0) >= RELEVANT:
            return 1.0 / rank
    return 0.0


def ndcg_at(ranked: Sequence[ParagraphKey], gold: dict[ParagraphKey, int], k: int) -> float:
    """Graded nDCG with gain 2^grade - 1, the ideal ranking taken from every judged grade."""

    def dcg(grades: Iterable[int]) -> float:
        return sum((2.0**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))

    ideal = dcg(sorted((g for g in gold.values() if g > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg(gold.get(key, 0) for key in ranked[:k]) / ideal


def judged_at(ranked: Sequence[ParagraphKey], gold: dict[ParagraphKey, int], k: int) -> float:
    """Share of the top ``k`` that was judged at all: how far the scores rest on pooling."""
    top = ranked[:k]
    return sum(1 for key in top if key in gold) / len(top) if top else 1.0


@dataclass(slots=True)
class QueryScore:
    query: Query
    recall_5: float
    recall_10: float
    recall_20: float
    rr: float
    ndcg_10: float
    judged_20: float
    seconds: float


def score_query(
    query: Query, ranked: Sequence[ParagraphKey], gold: dict[ParagraphKey, int], seconds: float
) -> QueryScore:
    return QueryScore(
        query=query,
        recall_5=recall_at(ranked, gold, 5),
        recall_10=recall_at(ranked, gold, 10),
        recall_20=recall_at(ranked, gold, 20),
        rr=reciprocal_rank(ranked, gold),
        ndcg_10=ndcg_at(ranked, gold, 10),
        judged_20=judged_at(ranked, gold, 20),
        seconds=seconds,
    )


@dataclass(slots=True)
class Summary:
    strategy: str
    queries: int
    recall_5: float
    recall_10: float
    recall_20: float
    mrr: float
    ndcg_10: float
    judged_20: float
    p50_ms: float
    p95_ms: float
    scores: list[QueryScore] = field(default_factory=list, repr=False)


def summarize(strategy: str, scores: Sequence[QueryScore]) -> Summary:
    if not scores:
        raise ValueError("no scores to summarize")
    ms = sorted(s.seconds * 1000 for s in scores)
    return Summary(
        strategy=strategy,
        queries=len(scores),
        recall_5=statistics.fmean(s.recall_5 for s in scores),
        recall_10=statistics.fmean(s.recall_10 for s in scores),
        recall_20=statistics.fmean(s.recall_20 for s in scores),
        mrr=statistics.fmean(s.rr for s in scores),
        ndcg_10=statistics.fmean(s.ndcg_10 for s in scores),
        judged_20=statistics.fmean(s.judged_20 for s in scores),
        p50_ms=_percentile(ms, 0.50),
        p95_ms=_percentile(ms, 0.95),
        scores=list(scores),
    )


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], samples: int = 10_000, seed: int = 16
) -> tuple[float, float, float]:
    """Mean of a - b over paired queries, with a 95% percentile bootstrap interval."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty score lists")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)  # noqa: S311 - resampling, not security
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(samples))
    return statistics.fmean(diffs), means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def _percentile(ordered: Sequence[float], q: float) -> float:
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


# ---------- database ----------


@dataclass(frozen=True, slots=True)
class StoredParagraph:
    id: int
    key: ParagraphKey
    content_sha: str
    label: str | None
    opinion_label: str | None
    title: str
    text: str


def load_paragraphs(conn: Connection, ids: Iterable[int]) -> dict[int, StoredParagraph]:
    """Paragraphs by id, with the key and hash prefix labels are stored under."""
    wanted = sorted(set(ids))
    if not wanted:
        return {}
    rows = conn.execute(
        select(
            paragraphs.c.id,
            judgments.c.source_path,
            paragraphs.c.ordinal,
            paragraphs.c.content_hash,
            paragraphs.c.label,
            paragraphs.c.opinion_label,
            judgments.c.title,
            paragraphs.c.text,
        )
        .join(judgments, judgments.c.id == paragraphs.c.judgment_id)
        .where(paragraphs.c.id.in_(wanted))
    )
    found = {}
    for r in rows:
        key = ParagraphKey(r.source_path, r.ordinal)
        sha = r.content_hash[:HASH_PREFIX]
        found[r.id] = StoredParagraph(r.id, key, sha, r.label, r.opinion_label, r.title, r.text)
    return found


def find_paragraphs(conn: Connection, keys: Iterable[ParagraphKey]) -> dict[ParagraphKey, int]:
    """Paragraph ids for keys; keys with no paragraph are left out."""
    wanted = set(keys)
    if not wanted:
        return {}
    paths = sorted({k.source_path for k in wanted})
    rows = conn.execute(
        select(paragraphs.c.id, judgments.c.source_path, paragraphs.c.ordinal)
        .join(judgments, judgments.c.id == paragraphs.c.judgment_id)
        .where(judgments.c.source_path.in_(paths))
    )
    found = {ParagraphKey(r.source_path, r.ordinal): r.id for r in rows}
    return {k: found[k] for k in wanted if k in found}


def stale_labels(conn: Connection, judgments_: Sequence[Judgment]) -> list[Judgment]:
    """Labels whose paragraph is gone or whose text changed since it was graded."""
    ids = find_paragraphs(conn, (j.key for j in judgments_))
    stored = load_paragraphs(conn, ids.values())
    stale = []
    for j in judgments_:
        paragraph_id = ids.get(j.key)
        if paragraph_id is None or stored[paragraph_id].content_sha != j.content_sha:
            stale.append(j)
    return stale


def load_excluded(path: Path) -> set[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}
