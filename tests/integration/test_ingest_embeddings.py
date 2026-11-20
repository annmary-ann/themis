"""Embedding stage against a real, migrated Postgres. Run with THEMIS_RUN_INTEGRATION=1.

Uses HashEmbedder, so no model is downloaded; test_local_embedder.py covers the model.
"""

import hashlib
import os
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, func, insert, select, text, update

from tests.fakes import HashEmbedder
from themis.db import make_engine
from themis.embedding.store import HNSW_INDEXES, nearest, search_sql, vector_literal
from themis.ingest.embed import embed_paragraphs
from themis.ingest.runs import start_run
from themis.storage.tables import ingest_runs, judgments, paragraph_embeddings, paragraphs

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]

LONG = " ".join(f"word{i}" for i in range(45))  # 45 tokens: 3 windows of 20, overlap 5
BAIL = "Bail is the rule and jail the exception."
HEADNOTE = "Headnote: the summary written by the reporter."
# year -> (kind, text) per paragraph, one judgment per year
PARAGRAPHS = {
    2022: [
        ("preamble", HEADNOTE),
        ("unnumbered", "Leave granted."),
        ("numbered", "The appellant was arrested without a warrant."),
        ("numbered", LONG),
    ],
    2023: [
        ("unnumbered", "Leave granted."),  # same text as in 2022: embedded once
        ("numbered", BAIL),
    ],
}


def sha(body: str) -> str:
    return hashlib.sha256(body.encode()).hexdigest()


@pytest.fixture
def engine() -> Iterator[Engine]:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE paragraph_embeddings, paragraphs, judgment_splits, judgment_texts, "
                "judgments, ingest_source_files, ingest_runs RESTART IDENTITY CASCADE"
            )
        )
    run_id = start_run(engine, "fixture", {})
    with engine.begin() as conn:
        for year, rows in PARAGRAPHS.items():
            judgment_id = conn.execute(
                insert(judgments)
                .values(
                    source_path=f"{year}_1",
                    year=year,
                    title="A versus B",
                    raw={},
                    record_hash="x",
                    first_run_id=run_id,
                    last_changed_run_id=run_id,
                )
                .returning(judgments.c.id)
            ).scalar_one()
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
    yield engine
    engine.dispose()


def stored(engine: Engine) -> dict[tuple[str, int], tuple[int, int, int]]:
    with engine.connect() as conn:
        rows = conn.execute(select(paragraph_embeddings))
        return {
            (r.content_hash, r.window_index): (r.char_start, r.char_end, r.tokens) for r in rows
        }


def test_embeds_each_distinct_court_text_once(engine: Engine) -> None:
    report = embed_paragraphs(engine, HashEmbedder(), [2022, 2023], chunk_size=2)

    assert (report.paragraphs, report.unique_texts, report.embedded) == (5, 4, 4)
    assert (report.windows, report.multi_window) == (6, 1)
    expected = {sha(b) for rows in PARAGRAPHS.values() for kind, b in rows if kind != "preamble"}
    assert {h for h, _ in stored(engine)} == expected


def test_long_paragraph_windows_cover_it_with_overlap(engine: Engine) -> None:
    embed_paragraphs(engine, HashEmbedder(), [2022])

    windows = sorted((w, v) for (h, w), v in stored(engine).items() if h == sha(LONG))
    pieces = [LONG[start:end].split() for _, (start, end, _) in windows]

    assert [len(p) for p in pieces] == [20, 20, 20]
    assert [p[0] for p in pieces] == ["word0", "word15", "word25"]
    assert pieces[-1][-1] == "word44"


def test_batches_hold_similar_lengths(engine: Engine) -> None:
    embedder = HashEmbedder(batch_size=2)

    embed_paragraphs(engine, embedder, [2022, 2023])

    lengths = [len(t.split()) for batch in embedder.batches for t in batch]
    assert lengths == sorted(lengths)


def test_rerun_embeds_nothing_and_records_the_run(engine: Engine) -> None:
    embed_paragraphs(engine, HashEmbedder(), [2022, 2023])
    again = HashEmbedder()

    report = embed_paragraphs(engine, again, [2022, 2023])

    assert (report.embedded, report.already_embedded, again.batches) == (0, 4, [])
    with engine.connect() as conn:
        run = conn.execute(select(ingest_runs).where(ingest_runs.c.id == report.run_id)).one()
    assert run.status == "succeeded"
    assert run.stats["already_embedded"] == 4


def test_changed_paragraph_text_embeds_only_the_new_text(engine: Engine) -> None:
    embed_paragraphs(engine, HashEmbedder(), [2022, 2023])
    new = "Bail is the rule, and jail the exception."
    with engine.begin() as conn:
        conn.execute(
            update(paragraphs)
            .where(paragraphs.c.content_hash == sha(BAIL))
            .values(text=new, content_hash=sha(new))
        )
    embedder = HashEmbedder()

    report = embed_paragraphs(engine, embedder, [2023])

    assert report.embedded == 1
    assert embedder.batches == [[new]]


def test_another_model_gets_its_own_vectors(engine: Engine) -> None:
    embed_paragraphs(engine, HashEmbedder(name="test/a"), [2022])

    report = embed_paragraphs(engine, HashEmbedder(name="test/b", dim=4), [2022])

    assert report.embedded == 3
    with engine.connect() as conn:
        per_model: dict[str, int] = dict(
            conn.execute(
                select(paragraph_embeddings.c.model, func.count()).group_by(
                    paragraph_embeddings.c.model
                )
            ).all()
        )
    assert per_model == {"test/a": 5, "test/b": 5}


def test_wrong_dimension_for_an_indexed_model_is_refused(engine: Engine) -> None:
    with pytest.raises(ValueError, match="index expects 384"):
        embed_paragraphs(engine, HashEmbedder(name="BAAI/bge-small-en-v1.5", dim=8), [2022])


def test_nearest_finds_the_matching_paragraph_through_the_hnsw_index(engine: Engine) -> None:
    model = "BAAI/bge-small-en-v1.5"
    embedder = HashEmbedder(name=model, dim=384)
    report = embed_paragraphs(engine, embedder, [2022, 2023])
    query = embedder.embed_query(BAIL)

    with engine.begin() as conn:
        hits = nearest(conn, model, query, limit=3)
        # On six rows the planner would rightly scan and sort; rule both out to check that
        # the index can serve this exact query (the model filter and the cast must match).
        conn.execute(text("SET LOCAL enable_seqscan = off"))
        conn.execute(text("SET LOCAL enable_sort = off"))
        plan = "\n".join(
            conn.scalars(
                text("EXPLAIN " + search_sql(model)),
                {"model": model, "q": vector_literal(query), "k": 3},
            )
        )

    assert hits[0].content_hash == sha(BAIL)
    assert hits[0].distance == pytest.approx(0.0, abs=1e-6)
    assert len({h.content_hash for h in hits}) == 3  # one hit per text, not per window
    assert HNSW_INDEXES[model][0] in plan
    assert report.index_bytes is not None
    assert report.index_bytes > 0
