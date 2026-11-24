"""What every retrieval strategy shares: filters, hits, and the ``Retriever`` interface.

ADR-0002: full-text, vector, hybrid and reranked search all implement ``Retriever``, so
the eval harness (#16) compares them on equal terms and the agent doesn't care which one
it's given. A hit is always a citable paragraph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import Connection

from themis.references.filters import StatuteFilter


@dataclass(frozen=True, slots=True)
class SearchFilters:
    year_from: int | None = None
    year_to: int | None = None
    # Judges on the bench, as the dataset spells them ("INDIRA BANERJEE"); any one matches.
    judges: tuple[str, ...] = ()
    statute: StatuteFilter | None = None

    @property
    def needs_judgments(self) -> bool:
        return self.year_from is not None or self.year_to is not None or bool(self.judges)


NO_FILTERS = SearchFilters()


def filter_sql(filters: SearchFilters, params: dict[str, Any]) -> tuple[str, str]:
    """(extra FROM, extra WHERE) restricting ``paragraphs p`` to ``filters``.

    Fills in the parameters it binds (year_from, year_to, judges, f_*). Every strategy
    uses this, so a filter means the same thing in full-text and vector search.
    """
    joins, conditions = "", []
    if filters.needs_judgments:
        joins = " JOIN judgments j ON j.id = p.judgment_id"
        if filters.year_from is not None:
            conditions.append("j.year >= :year_from")
            params["year_from"] = filters.year_from
        if filters.year_to is not None:
            conditions.append("j.year <= :year_to")
            params["year_to"] = filters.year_to
        if filters.judges:
            conditions.append("j.bench && CAST(:judges AS text[])")
            params["judges"] = [j.upper() for j in filters.judges]
    if filters.statute is not None:
        subquery, statute_params = filters.statute.paragraph_ids_sql()
        conditions.append(f"p.id IN ({subquery})")
        params.update(statute_params)
    where = "".join(f" AND {c}" for c in conditions)
    return joins, where


@dataclass(frozen=True, slots=True)
class Hit:
    paragraph_id: int
    judgment_id: int
    score: float  # higher is better; only comparable within one strategy
    details: dict[str, object] = field(default_factory=dict, compare=False)


class Retriever(Protocol):
    name: str

    def search(
        self, conn: Connection, query: str, filters: SearchFilters = NO_FILTERS, limit: int = 20
    ) -> list[Hit]: ...


def traced_search(
    retriever: Retriever, conn: Connection, query: str, filters: SearchFilters, limit: int
) -> list[Hit]:
    """``retriever.search`` inside a span with its strategy, filters and hit count (#26)."""
    from themis import tracing

    with tracing.span(
        f"retrieve {retriever.name}",
        {
            "themis.strategy": retriever.name,
            "themis.limit": limit,
            "themis.query_chars": len(query),
            "themis.filter.years": filters.year_from is not None or filters.year_to is not None,
            "themis.filter.judges": len(filters.judges),
            "themis.filter.statute": filters.statute.label if filters.statute else None,
        },
    ) as span:
        hits = retriever.search(conn, query, filters, limit)
        tracing.annotate(span, {"themis.hits": len(hits)})
        return hits
