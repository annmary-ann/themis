"""The agent's view of search: run a Retriever and load each hit's text and citation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from sqlalchemy import Connection, Engine, and_, func, literal, select
from sqlalchemy.dialects.postgresql import aggregate_order_by

from themis.agent.state import Passage
from themis.ingest.paragraphs import Paragraph, citation_anchor
from themis.retrieval.base import Retriever, SearchFilters, traced_search
from themis.storage.tables import judgments, paragraphs


def _passage(r: Any) -> Passage:
    paragraph = Paragraph(
        r.ordinal, r.kind, r.number, r.label, r.text, r.page_start, r.page_end,
        r.char_start, r.char_end, r.opinion, r.opinion_label,
    )  # fmt: skip
    return Passage(r.id, citation_anchor(r.title, paragraph, r.neutral_citation), r.text)


def _load(conn: Connection, ids: Sequence[int]) -> dict[int, Passage]:
    rows = conn.execute(
        select(paragraphs, judgments.c.title, judgments.c.neutral_citation)
        .join(judgments, judgments.c.id == paragraphs.c.judgment_id)
        .where(paragraphs.c.id.in_(ids))
    )
    return {r.id: _passage(r) for r in rows}


class DatabaseSearch:
    def __init__(self, engine: Engine, retriever: Retriever) -> None:
        self.engine = engine
        self.retriever = retriever

    def __call__(self, query: str, filters: SearchFilters, limit: int) -> Sequence[Passage]:
        with self.engine.connect() as conn:
            hits = traced_search(self.retriever, conn, query, filters, limit)
            ids = [h.paragraph_id for h in hits]
            if not ids:
                return []
            loaded = _load(conn, ids)
        return [loaded[i] for i in ids]

    def neighbours(self, ids: Sequence[int]) -> Mapping[int, Sequence[Passage]]:
        """The paragraphs just before and after each one, in the same judgment (#77).
        The preamble (parties, counsel, headnote) is never offered."""
        if not ids:
            return {}
        hit = paragraphs.alias("hit")
        pairs = (
            select(hit.c.id.label("hit"), paragraphs.c.id.label("near"))
            .join(
                paragraphs,
                and_(
                    paragraphs.c.judgment_id == hit.c.judgment_id,
                    paragraphs.c.ordinal.in_([hit.c.ordinal - 1, hit.c.ordinal + 1]),
                    paragraphs.c.kind != "preamble",
                ),
            )
            .where(hit.c.id.in_(ids))
            .order_by(hit.c.id, paragraphs.c.ordinal)
        )
        with self.engine.connect() as conn:
            found = [(r.hit, r.near) for r in conn.execute(pairs)]
            loaded = _load(conn, sorted({near for _, near in found}))
        out: dict[int, list[Passage]] = {}
        for hit_id, near in found:
            out.setdefault(hit_id, []).append(loaded[near])
        return out

    def judgment_texts(self, ids: Sequence[int]) -> list[str]:
        """The whole text of each judgment these paragraphs come from, one string per
        judgment (#79): its paragraphs in order."""
        if not ids:
            return []
        owners = select(paragraphs.c.judgment_id).where(paragraphs.c.id.in_(ids))
        query = (
            select(
                func.string_agg(
                    paragraphs.c.text, aggregate_order_by(literal("\n"), paragraphs.c.ordinal)
                )
            )
            .where(paragraphs.c.judgment_id.in_(owners))
            .group_by(paragraphs.c.judgment_id)
        )
        with self.engine.connect() as conn:
            return [t for (t,) in conn.execute(query)]
