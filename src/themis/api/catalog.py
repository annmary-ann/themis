"""Database reads behind the API: judgments, paragraphs, and search hits with context."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import Connection, Row, func, select

from themis.api import schemas
from themis.ingest.paragraphs import Paragraph, citation_anchor
from themis.retrieval.base import Hit
from themis.storage.tables import judgments, paragraphs

_PARAGRAPH = select(
    paragraphs,
    judgments.c.title,
    judgments.c.neutral_citation,
    judgments.c.year,
).join(judgments, judgments.c.id == paragraphs.c.judgment_id)

SNIPPET_CHARS = 300


def paragraph_url(paragraph_id: int) -> str:
    return f"/paragraphs/{paragraph_id}"


def _ref_fields(row: Row[Any]) -> dict[str, Any]:
    paragraph = Paragraph(
        row.ordinal,
        row.kind,
        row.number,
        row.label,
        row.text,
        row.page_start,
        row.page_end,
        row.char_start,
        row.char_end,
        row.opinion,
        row.opinion_label,
    )
    return {
        "paragraph_id": row.id,
        "judgment_id": row.judgment_id,
        "anchor": citation_anchor(row.title, paragraph, row.neutral_citation),
        "kind": row.kind,
        "label": row.label,
        "opinion": row.opinion,
        "opinion_label": row.opinion_label,
        "url": paragraph_url(row.id),
    }


def _paragraph(row: Row[Any]) -> schemas.Paragraph:
    return schemas.Paragraph(
        **_ref_fields(row),
        title=row.title,
        neutral_citation=row.neutral_citation,
        page_start=row.page_start,
        page_end=row.page_end,
        text=row.text,
    )


def paragraph_by_id(conn: Connection, paragraph_id: int) -> schemas.Paragraph | None:
    row = conn.execute(_PARAGRAPH.where(paragraphs.c.id == paragraph_id)).one_or_none()
    return _paragraph(row) if row else None


def paragraph_by_label(
    conn: Connection, judgment_id: int, label: str, opinion: int = 1
) -> schemas.Paragraph | None:
    """A numbered paragraph as cited ("para 12"). Each opinion numbers from 1, so the
    opinion picks which "para 12"; the lead opinion is 1."""
    row = conn.execute(
        _PARAGRAPH.where(
            paragraphs.c.judgment_id == judgment_id,
            paragraphs.c.kind == "numbered",
            paragraphs.c.label == label,
            paragraphs.c.opinion == opinion,
        )
        .order_by(paragraphs.c.ordinal)
        .limit(1)
    ).one_or_none()
    return _paragraph(row) if row else None


def judgment(conn: Connection, judgment_id: int) -> schemas.Judgment | None:
    row = conn.execute(select(judgments).where(judgments.c.id == judgment_id)).one_or_none()
    if row is None:
        return None
    opinions = conn.execute(
        select(
            paragraphs.c.opinion,
            func.max(paragraphs.c.opinion_label).label("label"),
            func.count().label("paragraphs"),
        )
        .where(paragraphs.c.judgment_id == judgment_id)
        .group_by(paragraphs.c.opinion)
        .order_by(paragraphs.c.opinion)
    ).all()
    return schemas.Judgment(
        id=row.id,
        title=row.title,
        neutral_citation=row.neutral_citation,
        report_citation=row.report_citation,
        year=row.year,
        decision_date=row.decision_date,
        bench=list(row.bench or []),
        petitioner=row.petitioner,
        respondent=row.respondent,
        disposal_nature=row.disposal_nature,
        headnote=row.headnote,
        paragraphs=sum(o.paragraphs for o in opinions),
        opinions=[
            schemas.OpinionSummary(opinion=o.opinion, label=o.label, paragraphs=o.paragraphs)
            for o in opinions
        ],
    )


def paragraph_refs(conn: Connection, ids: Sequence[int]) -> dict[int, schemas.ParagraphRef]:
    if not ids:
        return {}
    rows = conn.execute(_PARAGRAPH.where(paragraphs.c.id.in_(list(ids)))).all()
    return {row.id: schemas.ParagraphRef(**_ref_fields(row)) for row in rows}


def search_hits(conn: Connection, hits: Sequence[Hit]) -> list[schemas.SearchHit]:
    if not hits:
        return []
    rows = {
        row.id: row
        for row in conn.execute(
            _PARAGRAPH.where(paragraphs.c.id.in_([h.paragraph_id for h in hits]))
        )
    }
    results = []
    for rank, hit in enumerate(hits, start=1):
        row = rows[hit.paragraph_id]
        snippet = " ".join(row.text.split())
        if len(snippet) > SNIPPET_CHARS:
            snippet = snippet[:SNIPPET_CHARS].rsplit(" ", 1)[0] + " ..."
        results.append(
            schemas.SearchHit(
                **_ref_fields(row),
                rank=rank,
                score=hit.score,
                title=row.title,
                neutral_citation=row.neutral_citation,
                year=row.year,
                snippet=snippet,
            )
        )
    return results
