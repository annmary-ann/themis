"""Reference stage against a real, migrated Postgres. Run with THEMIS_RUN_INTEGRATION=1."""

import hashlib
import os
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, delete, insert, select, text, update

from tests.fakes import HashEmbedder
from themis.db import make_engine
from themis.embedding.store import nearest
from themis.ingest.embed import embed_paragraphs
from themis.ingest.references import ingest_references, link_citations
from themis.ingest.runs import start_run
from themis.references.filters import StatuteFilter
from themis.storage.tables import (
    judgment_references,
    judgments,
    paragraph_references,
    paragraphs,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]

BAIL = "Bail under Section 438 of the Code of Criminal Procedure, 1973 was refused."
MURDER = "The appellant was convicted under Sections 302 and 34 IPC. See [2021] 3 S.C.R. 100."
ARBITRATION = "An award may be set aside under Section 34 of the Act."
# year -> (source path, report citation, [(kind, text)])
JUDGMENTS = {
    2022: (
        "2022_1",
        "[2022] 1 S.C.R. 1",
        [
            ("preamble", "Headnote: Section 302 IPC; Article 21. Followed AIR 1978 SC 597."),
            ("numbered", MURDER),
            ("numbered", BAIL),
        ],
    ),
    2023: (
        "2023_1",
        "[2023] 1 S.C.R. 1",
        [
            (
                "numbered",
                "Under the Arbitration and Conciliation Act, 1996 (hereinafter “the Act”) "
                "the parties went to arbitration.",
            ),
            ("numbered", ARBITRATION),
            ("numbered", "Article 21 protects liberty. Followed [2022] 1 S.C.R. 1."),
        ],
    ),
}


def sha(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()


def add_judgment(engine: Engine, year: int, path: str, citation: str) -> int:
    run_id = start_run(engine, "fixture", {})
    with engine.begin() as conn:
        return int(
            conn.execute(
                insert(judgments)
                .values(
                    source_path=path,
                    year=year,
                    title="A versus B",
                    report_citation=citation,
                    raw={},
                    record_hash="x",
                    first_run_id=run_id,
                    last_changed_run_id=run_id,
                )
                .returning(judgments.c.id)
            ).scalar_one()
        )


def add_paragraphs(engine: Engine, judgment_id: int, rows: list[tuple[str, str]]) -> None:
    with engine.begin() as conn:
        conn.execute(delete(paragraphs).where(paragraphs.c.judgment_id == judgment_id))
        conn.execute(
            insert(paragraphs),
            [
                {
                    "judgment_id": judgment_id,
                    "ordinal": i,
                    "kind": kind,
                    "number": i if kind == "numbered" else None,
                    "label": str(i) if kind == "numbered" else None,
                    "text": body,
                    "page_start": 1,
                    "page_end": 1,
                    "char_start": 0,
                    "char_end": len(body),
                    "content_hash": sha(body),
                }
                for i, (kind, body) in enumerate(rows, start=1)
            ],
        )


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE paragraph_references, judgment_references, paragraph_embeddings, "
                "paragraphs, judgment_splits, judgment_texts, judgments, ingest_source_files, "
                "ingest_runs RESTART IDENTITY CASCADE"
            )
        )
    for year, (path, citation, rows) in JUDGMENTS.items():
        add_paragraphs(engine, add_judgment(engine, year, path, citation), rows)
    yield engine
    engine.dispose()


def stored(engine: Engine, kind: str | None = None) -> list[tuple[str | None, ...]]:
    query = select(
        paragraph_references.c.kind,
        paragraph_references.c.provision,
        paragraph_references.c.statute_id,
        paragraph_references.c.resolution,
        paragraph_references.c.citation,
    ).order_by(paragraph_references.c.id)
    if kind:
        query = query.where(paragraph_references.c.kind == kind)
    with engine.connect() as conn:
        return [tuple(row) for row in conn.execute(query)]


def test_extracts_provisions_but_not_from_headnotes(engine: Engine) -> None:
    report = ingest_references(engine, [2022, 2023])

    assert [(y.extracted, y.unchanged) for y in report.years] == [(1, 0), (1, 0)]
    sections = [(p, s, r) for k, p, s, r, _ in stored(engine) if k != "citation"]
    assert sections == [
        ("302", "ipc", "named"),  # one list, one statute: both named
        ("34", "ipc", "named"),
        ("438", "crpc", "named"),
        ("34", "arbitration-act-1996", "defined"),  # the headnote's Section 302 is skipped
        ("21", "constitution", "default"),
    ]


def test_cited_judgment_in_the_corpus_is_linked(engine: Engine) -> None:
    ingest_references(engine, [2022, 2023])

    with engine.connect() as conn:
        rows = conn.execute(
            select(
                paragraph_references.c.citation,
                judgments.c.source_path,
            ).outerjoin(judgments, judgments.c.id == paragraph_references.c.cited_judgment_id)
        ).all()
    assert sorted((c, p) for c, p in rows if c) == [
        ("[2021] 3 SCR 100", None),  # not in the corpus
        ("[2022] 1 SCR 1", "2022_1"),
    ]


def test_a_judgment_ingested_later_is_linked_on_the_next_run(engine: Engine) -> None:
    ingest_references(engine, [2022, 2023])
    add_judgment(engine, 2021, "2021_1", "[2021] 3 S.C.R. 100")

    assert link_citations(engine) == 1
    assert link_citations(engine) == 0


def test_rerun_skips_unchanged_judgments(engine: Engine) -> None:
    ingest_references(engine, [2022, 2023])
    before = stored(engine)

    report = ingest_references(engine, [2022, 2023])

    assert [(y.extracted, y.unchanged) for y in report.years] == [(0, 1), (0, 1)]
    assert stored(engine) == before


def test_a_resplit_judgment_is_extracted_again(engine: Engine) -> None:
    ingest_references(engine, [2022])
    with engine.connect() as conn:
        judgment_id = conn.scalar(select(judgments.c.id).where(judgments.c.year == 2022))
    assert judgment_id is not None
    add_paragraphs(engine, judgment_id, [("numbered", "Section 420 IPC applies.")])

    report = ingest_references(engine, [2022])

    assert report.years[0].extracted == 1
    assert [(p, s) for k, p, s, _, _ in stored(engine) if k == "section"] == [("420", "ipc")]


def test_a_new_extractor_version_redoes_everything(engine: Engine) -> None:
    ingest_references(engine, [2022, 2023])
    with engine.begin() as conn:
        conn.execute(update(judgment_references).values(extractor_version="0"))

    report = ingest_references(engine, [2022, 2023])

    assert [y.extracted for y in report.years] == [1, 1]


def test_vector_search_can_filter_by_statute(engine: Engine) -> None:
    ingest_references(engine, [2022, 2023])
    model = "BAAI/bge-small-en-v1.5"
    embedder = HashEmbedder(name=model, dim=384)
    embed_paragraphs(engine, embedder, [2022, 2023])
    query = embedder.embed_query(ARBITRATION)  # nearest overall is the arbitration paragraph

    with engine.begin() as conn:
        anything = nearest(conn, model, query, limit=1)
    with engine.begin() as conn:
        crpc = nearest(conn, model, query, limit=5, statute=StatuteFilter("crpc"))
    with engine.begin() as conn:
        ipc_302 = nearest(conn, model, query, limit=5, statute=StatuteFilter("ipc", "302"))
    with engine.begin() as conn:
        ipc_420 = nearest(conn, model, query, limit=5, statute=StatuteFilter("ipc", "420"))

    assert anything[0].content_hash == sha(ARBITRATION)
    assert [h.content_hash for h in crpc] == [sha(BAIL)]
    assert [h.content_hash for h in ipc_302] == [sha(MURDER)]
    assert ipc_420 == []
