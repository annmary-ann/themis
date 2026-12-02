"""The agent end to end over a real database and full-text search, with a scripted model."""

import hashlib
import json
import os
from collections.abc import Iterator, Sequence

import pytest
from sqlalchemy import Engine, insert, text

pytest.importorskip("langgraph.graph", exc_type=ImportError)

from tests.fakes import OverlapNLI
from themis.agent.graph import Agent
from themis.agent.search import DatabaseSearch
from themis.db import make_engine
from themis.ingest.runs import start_run
from themis.llm.base import Message, Params
from themis.llm.fake import FakeProvider
from themis.llm.wrappers import MemoryRecorder, Recording
from themis.retrieval.fulltext import FullTextRetriever
from themis.storage.tables import judgments, paragraphs
from themis.verify.verifier import Verifier

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("THEMIS_RUN_INTEGRATION") != "1",
        reason="set THEMIS_RUN_INTEGRATION=1 with a migrated database",
    ),
]

PARAGRAPHS = [
    "Bail is the rule and jail the exception for an undertrial prisoner.",
    "An undertrial held for years without trial must be released on bail under Article 21.",
    "The appeal is dismissed and the parties shall bear their own costs.",
]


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
    run_id = start_run(engine, "fixture", {})
    with engine.begin() as conn:
        judgment_id = conn.execute(
            insert(judgments)
            .values(source_path="j1", year=2022, title="Satender versus CBI", raw={},
                    neutral_citation="2022 INSC 735", record_hash="x",
                    first_run_id=run_id, last_changed_run_id=run_id)
            .returning(judgments.c.id)
        ).scalar_one()  # fmt: skip
        conn.execute(
            insert(paragraphs),
            [
                {"judgment_id": judgment_id, "ordinal": i, "kind": "numbered", "number": i,
                 "label": str(i), "text": body, "page_start": 1, "page_end": 1,
                 "char_start": 0, "char_end": len(body),
                 "content_hash": hashlib.sha256(body.encode()).hexdigest()}
                for i, body in enumerate(PARAGRAPHS, start=1)
            ],
        )  # fmt: skip
    yield engine
    engine.dispose()


def model(messages: Sequence[Message], _params: Params) -> str:
    system = messages[0].content
    if "in scope" in system:
        return json.dumps(
            {"category": "indian_law", "reason": "bail", "year_from": None, "year_to": None}
        )
    if "search queries" in system:
        return json.dumps({"queries": ["undertrial bail"]})
    if "For each source" in system:
        sources = messages[1].content
        relevant = [f"S{i}" for i in range(1, 4) if f"[S{i}]" in sources and "dismissed" not in
                    sources.split(f"[S{i}]")[1].split("[S")[0]]  # fmt: skip
        return json.dumps({"relevant": relevant})
    return (
        "Bail is the rule and jail the exception for an undertrial prisoner [S1]. "
        "An undertrial held for years without trial must be released on bail [S2]."
    )


def test_answers_a_question_end_to_end_with_citations(engine: Engine) -> None:
    agent = Agent(
        Recording(FakeProvider(model), MemoryRecorder()),
        DatabaseSearch(engine, FullTextRetriever()),
        Verifier(OverlapNLI()),
    )

    result = agent.ask("Can an undertrial get bail after years in jail?")

    assert result.status == "answered"
    assert len(result.citations) == 2
    assert all("Satender v. CBI, 2022 INSC 735, para" in c.anchor for c in result.citations)
    assert "dismissed" not in " ".join(c.anchor for c in result.citations)


def test_neighbours_are_the_paragraphs_either_side_in_the_same_judgment(engine: Engine) -> None:
    search = DatabaseSearch(engine, FullTextRetriever())
    with engine.connect() as conn:
        ids: dict[int, int] = dict(conn.execute(text("SELECT ordinal, id FROM paragraphs")).all())

    found = search.neighbours([ids[1], ids[2]])

    assert [p.paragraph_id for p in found[ids[1]]] == [ids[2]]  # para 1 has no para 0
    assert [p.paragraph_id for p in found[ids[2]]] == [ids[1], ids[3]]
    assert "para 3" in found[ids[2]][1].anchor
    assert search.neighbours([]) == {}


def test_a_preamble_is_never_offered_as_a_neighbour(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE paragraphs SET kind = 'preamble', number = NULL WHERE ordinal = 1")
        )
        ids: dict[int, int] = dict(conn.execute(text("SELECT ordinal, id FROM paragraphs")).all())

    found = DatabaseSearch(engine, FullTextRetriever()).neighbours([ids[2]])

    assert [p.paragraph_id for p in found[ids[2]]] == [ids[3]]


def test_judgment_texts_are_whole_judgments_in_paragraph_order(engine: Engine) -> None:
    search = DatabaseSearch(engine, FullTextRetriever())
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT id, text FROM paragraphs ORDER BY ordinal")).all()

    found = search.judgment_texts([rows[2].id, rows[0].id])  # two paragraphs, one judgment

    assert found == ["\n".join(r.text for r in rows)]
    assert search.judgment_texts([]) == []
