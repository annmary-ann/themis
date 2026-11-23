"""Hybrid search: run several strategies and merge their rankings (ADR-0002, ADR-0011).

Reciprocal rank fusion scores a paragraph by its positions, never its raw scores:

    score = sum over strategies of 1 / (k + rank)

so full-text ``ts_rank_cd`` and cosine similarity never need to share a scale. A
paragraph near the top of both lists beats one at the very top of only one. ``k = 60``
is the value from the original RRF paper (Cormack et al., 2009); a larger ``k`` flattens
the difference between neighbouring ranks.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import Connection

from themis.retrieval.base import NO_FILTERS, Hit, Retriever, SearchFilters

RRF_K = 60
# Each strategy contributes this many candidates; the reranker (#15) reads the top
# THEMIS_RERANK_DEPTH of the fused list (20 by default, #16).
DEPTH = 50


def reciprocal_rank_fusion(
    rankings: Sequence[tuple[str, Sequence[Hit]]], k: int = RRF_K
) -> list[Hit]:
    """Merge ``(strategy name, hits best first)`` lists into one, best first.

    Each fused hit's details give its 1-based rank in every list that found it. Ties go
    to the lower paragraph id, so the order is stable.
    """
    scores: dict[int, float] = {}
    judgments: dict[int, int] = {}
    ranks: dict[int, dict[str, int]] = {}
    for name, hits in rankings:
        seen: set[int] = set()
        for rank, hit in enumerate(hits, start=1):
            if hit.paragraph_id in seen:  # a list should not vote twice for one paragraph
                continue
            seen.add(hit.paragraph_id)
            scores[hit.paragraph_id] = scores.get(hit.paragraph_id, 0.0) + 1.0 / (k + rank)
            judgments[hit.paragraph_id] = hit.judgment_id
            ranks.setdefault(hit.paragraph_id, {})[name] = rank
    order = sorted(scores, key=lambda pid: (-scores[pid], pid))
    return [Hit(pid, judgments[pid], scores[pid], {"ranks": ranks[pid]}) for pid in order]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: Sequence[Retriever], depth: int = DEPTH, k: int = RRF_K) -> None:
        if len(retrievers) < 2:
            msg = "hybrid search needs at least two strategies"
            raise ValueError(msg)
        self._retrievers = list(retrievers)
        self._depth = depth
        self._k = k

    def search(
        self, conn: Connection, query: str, filters: SearchFilters = NO_FILTERS, limit: int = 20
    ) -> list[Hit]:
        depth = max(self._depth, limit)
        rankings = [(r.name, r.search(conn, query, filters, depth)) for r in self._retrievers]
        return reciprocal_rank_fusion(rankings, self._k)[:limit]
