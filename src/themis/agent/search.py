"""The agent's view of search: run a Retriever and load each hit's text and citation."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import Engine, select

from themis.agent.state import Passage
from themis.ingest.paragraphs import Paragraph, citation_anchor
from themis.retrieval.base import Retriever, SearchFilters, traced_search
from themis.storage.tables import judgments, paragraphs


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
            rows = {
                r.id: r
                for r in conn.execute(
                    select(paragraphs, judgments.c.title, judgments.c.neutral_citation)
                    .join(judgments, judgments.c.id == paragraphs.c.judgment_id)
                    .where(paragraphs.c.id.in_(ids))
                )
            }
        passages = []
        for paragraph_id in ids:
            r = rows[paragraph_id]
            paragraph = Paragraph(
                r.ordinal, r.kind, r.number, r.label, r.text, r.page_start, r.page_end,
                r.char_start, r.char_end, r.opinion, r.opinion_label,
            )  # fmt: skip
            anchor = citation_anchor(r.title, paragraph, r.neutral_citation)
            passages.append(Passage(paragraph_id, anchor, r.text))
        return passages
