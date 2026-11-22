"""Vector and hybrid search against a real, migrated Postgres. Run with THEMIS_RUN_INTEGRATION=1.

HashEmbedder gives a text's own vector to a query identical to it (distance 0) and
unrelated vectors to everything else, so "query = a paragraph's text" picks out that
paragraph and the filters decide what else may appear.
"""

import hashlib
import os
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, insert, select, text

from tests.fakes import HashEmbedder, OverlapReranker
from themis.db import make_engine
from themis.ingest.embed import embed_paragraphs
from themis.ingest.references import ingest_references
from themis.ingest.runs import start_run
from themis.references.filters import StatuteFilter
from themis.retrieval.base import Hit, SearchFilters
from themis.retrieval.fulltext import FullTextRetriever
from themis.retrieval.hybrid import HybridRetriever
from themis.retrieval.rerank import RerankedRetriever
from themis.retrieval.vector import VectorRetriever
from themis.storage.tables import judgments, paragraphs

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]

INDEXED = "BAAI/bge-small-en-v1.5"  # has an HNSW index (migration 0005)
UNINDEXED = "test/hash"  # searched exactly
LEAVE = "Leave granted."
ANTICIPATORY = "Anticipatory bail under Section 438 CrPC was refused by the court."
MURDER = "The conviction under Section 302 IPC for murder was upheld."
UNDERTRIAL = "Prolonged incarceration of an undertrial violates Article 21."
HEADNOTE = "Headnote: Prolonged incarceration of an undertrial violates Article 21."

# (year, bench, [(kind, text)])
CORPUS = [
    (
        2019,
        ["INDIRA BANERJEE"],
        [("unnumbered", LEAVE), ("numbered", ANTICIPATORY), ("numbered", MURDER)],
    ),
    (
        2022,
        ["UDAY UMESH LALIT", "S. RAVINDRA BHAT"],
        [
            ("preamble", HEADNOTE),
            ("unnumbered", LEAVE),  # same text as 2019: one vector, two paragraphs
            ("numbered", UNDERTRIAL),
            ("numbered", "Bail under Section 439 CrPC was granted to the undertrial."),
            ("numbered", "The Supreme Court of India decided the land dispute."),
        ],
    ),
]


@pytest.fixture(scope="module")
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
    run_id = start_run(engine, "fixture", {})
    with engine.begin() as conn:
        for n, (year, bench, rows) in enumerate(CORPUS):
            judgment_id = conn.execute(
                insert(judgments)
                .values(source_path=f"j{n}", year=year, title=f"Case {n}", bench=bench, raw={},
                        record_hash="x", first_run_id=run_id, last_changed_run_id=run_id)
                .returning(judgments.c.id)
            ).scalar_one()  # fmt: skip
            conn.execute(
                insert(paragraphs),
                [
                    {"judgment_id": judgment_id, "ordinal": i, "kind": kind,
                     "number": i if kind == "numbered" else None,
                     "label": str(i) if kind == "numbered" else None, "text": body,
                     "page_start": 1, "page_end": 1, "char_start": 0, "char_end": len(body),
                     "content_hash": hashlib.sha256(body.encode()).hexdigest()}
                    for i, (kind, body) in enumerate(rows, start=1)
                ],
            )  # fmt: skip
    ingest_references(engine, [2019, 2022])
    embed_paragraphs(engine, HashEmbedder(name=INDEXED, dim=384), [2019, 2022])
    embed_paragraphs(engine, HashEmbedder(name=UNINDEXED, dim=384), [2022])  # 2022 only
    yield engine
    engine.dispose()


def run(
    engine: Engine,
    query: str,
    filters: SearchFilters | None = None,
    model: str = INDEXED,
    limit: int = 10,
) -> list[tuple[str, int, Hit]]:
    """(text, year, hit) per result, best first."""
    retriever = VectorRetriever(HashEmbedder(name=model, dim=384))
    with engine.begin() as conn:
        hits = retriever.search(conn, query, filters or SearchFilters(), limit)
        rows = conn.execute(
            select(paragraphs.c.id, paragraphs.c.text, judgments.c.year).join(
                judgments, judgments.c.id == paragraphs.c.judgment_id
            )
        )
        by_id = {r.id: (r.text, r.year) for r in rows}
    return [(*by_id[h.paragraph_id], h) for h in hits]


def test_identical_text_is_the_nearest_with_full_score(engine: Engine) -> None:
    found = run(engine, MURDER)

    assert found[0][0] == MURDER
    assert found[0][2].score == pytest.approx(1.0, abs=1e-4)
    assert found[0][2].details["distance"] == pytest.approx(0.0, abs=1e-4)
    assert [h.score for *_, h in found] == sorted((h.score for *_, h in found), reverse=True)


def test_a_repeated_text_returns_every_paragraph_with_one_score(engine: Engine) -> None:
    found = run(engine, LEAVE)

    assert [(t, y) for t, y, _ in found[:2]] == [(LEAVE, 2019), (LEAVE, 2022)]
    assert found[0][2].score == found[1][2].score


def test_headnotes_are_never_returned(engine: Engine) -> None:
    found = run(engine, HEADNOTE)

    assert HEADNOTE not in [t for t, _, _ in found]
    assert len(found) == 7  # every court paragraph, nothing else


def test_year_filter(engine: Engine) -> None:
    found = run(engine, LEAVE, SearchFilters(year_from=2022, year_to=2022))

    assert found[0][:2] == (LEAVE, 2022)
    assert {y for _, y, _ in found} == {2022}


def test_judge_filter_drops_the_identical_text_from_another_bench(engine: Engine) -> None:
    found = run(engine, ANTICIPATORY, SearchFilters(judges=("Uday Umesh Lalit",)))

    assert ANTICIPATORY not in [t for t, _, _ in found]
    assert {y for _, y, _ in found} == {2022}
    assert len(found) == 4


def test_statute_filter(engine: Engine) -> None:
    found = run(engine, MURDER, SearchFilters(statute=StatuteFilter("crpc")))

    assert sorted(t for t, _, _ in found) == [
        ANTICIPATORY,
        "Bail under Section 439 CrPC was granted to the undertrial.",
    ]


def test_limit_counts_paragraphs(engine: Engine) -> None:
    assert len(run(engine, LEAVE, limit=1)) == 1


def test_only_embedded_years_can_be_found(engine: Engine) -> None:
    found = run(engine, ANTICIPATORY, model=UNINDEXED)

    # This model embedded 2022 only. 2019's own texts are missing; its "Leave granted."
    # is found because 2022 has the same text, and vectors belong to texts.
    assert sorted((t, y) for t, y, _ in found if y == 2019) == [(LEAVE, 2019)]
    assert len(found) == 5


def test_hybrid_ranks_a_paragraph_both_strategies_found_first(engine: Engine) -> None:
    hybrid = HybridRetriever(
        [FullTextRetriever(), VectorRetriever(HashEmbedder(name=INDEXED, dim=384))]
    )
    with engine.begin() as conn:
        hits = hybrid.search(conn, UNDERTRIAL, SearchFilters(), limit=10)
        top = conn.scalar(select(paragraphs.c.text).where(paragraphs.c.id == hits[0].paragraph_id))

    assert top == UNDERTRIAL
    assert hits[0].details["ranks"] == {"fulltext": 1, "vector": 1}
    # Every court paragraph comes back: the vector list has them all.
    assert len(hits) == 7
    assert all("vector" in h.details["ranks"] for h in hits)  # type: ignore[operator]


def test_hybrid_rerank_reads_paragraph_texts_and_reorders(engine: Engine) -> None:
    hybrid = HybridRetriever(
        [FullTextRetriever(), VectorRetriever(HashEmbedder(name=INDEXED, dim=384))]
    )
    reranker = OverlapReranker()
    retriever = RerankedRetriever(hybrid, reranker)
    query = "bail undertrial granted"
    with engine.begin() as conn:
        hits = retriever.search(conn, query, SearchFilters(year_from=2022), limit=3)
        top = conn.scalar(select(paragraphs.c.text).where(paragraphs.c.id == hits[0].paragraph_id))

    assert top == "Bail under Section 439 CrPC was granted to the undertrial."
    assert hits[0].score == 3.0
    assert sum(len(c) for c in reranker.calls) == 4  # the 2022 court paragraphs, once each
    assert HEADNOTE not in [t for call in reranker.calls for t in call]
