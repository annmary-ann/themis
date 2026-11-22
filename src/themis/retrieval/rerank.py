"""Reranking: a cross-encoder reads the question with each candidate and reorders them.

``RerankedRetriever`` wraps any retriever (hybrid, normally; ADR-0002). How it runs
(ADR-0012):

1. Take the base retriever's top ``depth`` (50) candidates.
2. Score them **in the base order, a few at a time**.
3. Before each group, check the **latency budget**: a group that would probably end past
   it (judged by how long the previous group took) is not started. Candidates not
   scored keep their base order, after every scored one. The best candidates are always
   scored first, so a tight budget degrades the result gradually.

Cross-encoder scores are only comparable within one query. Each hit keeps the base
retriever's details, plus ``base_rank`` and whether it was reranked.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Protocol

from sqlalchemy import Connection, text

from themis.retrieval.base import NO_FILTERS, Hit, Retriever, SearchFilters

DEPTH = 50
# Candidates scored between budget checks. The local model scores one text at a time
# anyway (no padding; ADR-0012), so small groups cost nothing and track the budget closely.
GROUP = 5


class Reranker(Protocol):
    @property
    def name(self) -> str: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Relevance of each text to ``query``, higher is better, in the order given."""
        ...


class RerankedRetriever:
    def __init__(
        self,
        base: Retriever,
        reranker: Reranker,
        depth: int = DEPTH,
        budget_ms: float = 0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """``budget_ms = 0`` means no budget: every candidate is scored."""
        self.name = f"{base.name}-rerank"
        self._base = base
        self._reranker = reranker
        self._depth = depth
        self._budget_ms = budget_ms
        self._clock = clock

    def search(
        self, conn: Connection, query: str, filters: SearchFilters = NO_FILTERS, limit: int = 20
    ) -> list[Hit]:
        started = self._clock()
        candidates = self._base.search(conn, query, filters, max(self._depth, limit))
        if not candidates:
            return []
        rows = conn.execute(
            text("SELECT id, text FROM paragraphs WHERE id = ANY(:ids)"),
            {"ids": [c.paragraph_id for c in candidates]},
        )
        texts: dict[int, str] = {row.id: row.text for row in rows}
        scores: dict[int, float] = {}
        last_group_ms = 0.0
        for begin in range(0, len(candidates), GROUP):
            group_started = self._clock()
            elapsed_ms = (group_started - started) * 1000
            if scores and self._budget_ms and elapsed_ms + last_group_ms > self._budget_ms:
                break
            group = candidates[begin : begin + GROUP]
            values = self._reranker.score(query, [texts[c.paragraph_id] for c in group])
            scores.update(zip((c.paragraph_id for c in group), values, strict=True))
            last_group_ms = (self._clock() - group_started) * 1000
        reranked: list[tuple[float, int, Hit]] = []
        rest: list[Hit] = []
        for base_rank, hit in enumerate(candidates, start=1):
            details = {**hit.details, "base_rank": base_rank}
            if hit.paragraph_id in scores:
                score = scores[hit.paragraph_id]
                hit = Hit(hit.paragraph_id, hit.judgment_id, score, details)
                reranked.append((-score, base_rank, hit))
            else:
                details["reranked"] = False
                rest.append(Hit(hit.paragraph_id, hit.judgment_id, hit.score, details))
        reranked.sort(key=lambda item: item[:2])
        return ([hit for *_, hit in reranked] + rest)[:limit]
