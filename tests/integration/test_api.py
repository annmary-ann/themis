"""The API over a real database, with full-text search and a scripted model."""

import hashlib
import json
import os
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, insert, text

pytest.importorskip("langgraph.graph", exc_type=ImportError)

from tests.fakes import OverlapNLI
from tests.integration.test_agent import model
from themis.agent.graph import Agent
from themis.agent.search import DatabaseSearch
from themis.api import catalog
from themis.api.app import Services, create_app
from themis.db import make_engine
from themis.ingest.runs import start_run
from themis.llm.fake import FakeProvider
from themis.llm.wrappers import Recorder, Recording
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

# (kind, label, opinion, opinion label, text)
PARAGRAPHS: list[tuple[str, str | None, int, str | None, str]] = [
    ("preamble", None, 1, None, "Criminal Appeal No. 1 of 2022"),
    (
        "numbered",
        "1",
        1,
        "Kaul, J.",
        "Bail is the rule and jail the exception for an undertrial prisoner.",
    ),
    (
        "numbered",
        "2",
        1,
        "Kaul, J.",
        "An undertrial held for years without trial must be released on bail.",
    ),
    (
        "numbered",
        "1",
        2,
        "Sundresh, J.",
        "I agree, and add that the appeal is dismissed with costs.",
    ),
]


@pytest.fixture
def ids() -> Iterator[dict[str, Any]]:
    engine = make_engine()
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE paragraph_references, judgment_references, paragraph_embeddings, "
                "paragraphs, judgment_splits, judgment_texts, judgments, ingest_source_files, "
                "ingest_runs, llm_calls RESTART IDENTITY CASCADE"
            )
        )
    run_id = start_run(engine, "fixture", {})
    with engine.begin() as conn:
        judgment_id = conn.execute(
            insert(judgments)
            .values(source_path="j1", year=2022, title="Satender versus CBI", raw={},
                    neutral_citation="2022 INSC 735", record_hash="x", bench=["S.K. KAUL"],
                    first_run_id=run_id, last_changed_run_id=run_id)
            .returning(judgments.c.id)
        ).scalar_one()  # fmt: skip
        paragraph_ids = conn.execute(
            insert(paragraphs).returning(paragraphs.c.id, sort_by_parameter_order=True),
            [
                {"judgment_id": judgment_id, "ordinal": i, "kind": kind,
                 "number": int(label) if label else None, "label": label, "text": body,
                 "page_start": 1, "page_end": 1, "char_start": 0, "char_end": len(body),
                 "content_hash": hashlib.sha256(body.encode()).hexdigest(),
                 "opinion": opinion, "opinion_label": opinion_label}
                for i, (kind, label, opinion, opinion_label, body) in enumerate(PARAGRAPHS)
            ],
        ).scalars().all()  # fmt: skip
    yield {"engine": engine, "judgment": judgment_id, "paragraphs": list(paragraph_ids)}
    engine.dispose()


def api(engine: Engine) -> TestClient:
    def agent(recorder: Recorder) -> Agent:
        return Agent(
            Recording(FakeProvider(model), recorder),
            DatabaseSearch(engine, FullTextRetriever()),
            Verifier(OverlapNLI()),
        )

    def refs(ids: Any) -> Any:
        with engine.connect() as conn:
            return catalog.paragraph_refs(conn, ids)

    def database() -> None:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    services = Services(
        engine=engine,
        retriever=lambda _name: FullTextRetriever(),
        agent=agent,
        paragraph_refs=refs,
        readiness={"database": database},
        default_strategy="fulltext",
    )
    return TestClient(create_app(services))


def test_search_returns_citable_hits_with_filters(ids: dict[str, Any]) -> None:
    c = api(ids["engine"])

    found = c.get("/search", params={"q": "undertrial bail"}).json()
    none = c.get("/search", params={"q": "undertrial bail", "year_from": 2023}).json()
    judged = c.get("/search", params={"q": "undertrial bail", "judge": "s.k. kaul"}).json()

    assert found["strategy"] == "fulltext"
    assert sorted(h["label"] for h in found["hits"]) == ["1", "2"]
    hit = found["hits"][0]
    assert hit["rank"] == 1
    assert hit["anchor"].startswith("[Satender v. CBI, 2022 INSC 735, para ")
    assert hit["url"] == f"/paragraphs/{hit['paragraph_id']}"
    assert hit["year"] == 2022
    assert none["hits"] == []
    assert len(judged["hits"]) == 2


def test_judgment_metadata_counts_each_opinion(ids: dict[str, Any]) -> None:
    body = api(ids["engine"]).get(f"/judgments/{ids['judgment']}").json()

    assert body["title"] == "Satender versus CBI"
    assert body["neutral_citation"] == "2022 INSC 735"
    assert body["bench"] == ["S.K. KAUL"]
    assert body["paragraphs"] == 4
    assert body["opinions"] == [
        {"opinion": 1, "label": "Kaul, J.", "paragraphs": 3},
        {"opinion": 2, "label": "Sundresh, J.", "paragraphs": 1},
    ]


def test_a_paragraph_number_is_looked_up_within_an_opinion(ids: dict[str, Any]) -> None:
    c = api(ids["engine"])
    base = f"/judgments/{ids['judgment']}/paragraphs/1"

    lead = c.get(base).json()
    concurring = c.get(base, params={"opinion": 2}).json()

    assert lead["text"].startswith("Bail is the rule")
    assert concurring["text"].startswith("I agree")
    assert concurring["anchor"] == "[Satender v. CBI, 2022 INSC 735, para 1, Sundresh, J.]"


def test_any_paragraph_opens_by_id(ids: dict[str, Any]) -> None:
    preamble_id = ids["paragraphs"][0]

    body = api(ids["engine"]).get(f"/paragraphs/{preamble_id}").json()

    assert body["kind"] == "preamble"
    assert body["label"] is None
    assert body["text"] == "Criminal Appeal No. 1 of 2022"


@pytest.mark.parametrize(
    "path",
    ["/judgments/999999", "/judgments/{j}/paragraphs/77", "/judgments/{j}/paragraphs/2?opinion=2",
     "/paragraphs/999999"],
)  # fmt: skip
def test_missing_things_are_404(ids: dict[str, Any], path: str) -> None:
    response = api(ids["engine"]).get(path.format(j=ids["judgment"]))

    assert response.status_code == 404
    assert "detail" in response.json()


def test_ask_end_to_end_links_every_citation_to_a_real_paragraph(ids: dict[str, Any]) -> None:
    c = api(ids["engine"])

    response = c.post("/ask", json={"question": "Can an undertrial get bail after years in jail?"})

    blocks = [b for b in response.text.strip().split("\n\n")]
    final = json.loads(blocks[-1].split("data: ", 1)[1])
    assert final["status"] == "answered"
    assert len(final["citations"]) == 2
    for citation in final["citations"]:
        opened = c.get(citation["paragraph"]["url"])
        assert opened.status_code == 200
        assert opened.json()["judgment_id"] == ids["judgment"]
        assert "dismissed" not in opened.json()["text"]


def test_readyz_with_the_database_up(ids: dict[str, Any]) -> None:
    response = api(ids["engine"]).get("/readyz")

    assert response.status_code == 200
    assert response.json()["checks"] == {"database": "ok"}


def test_a_query_past_the_statement_timeout_is_a_504() -> None:
    from themis.retrieval.base import Hit

    class Slow:
        name = "slow"

        def search(self, conn: Any, *_args: object) -> list[Hit]:
            conn.execute(text("SELECT pg_sleep(1)"))
            return []

    engine = make_engine(statement_timeout_ms=100)
    services = Services(
        engine=engine,
        retriever=lambda _name: Slow(),  # type: ignore[arg-type,return-value]
        agent=lambda _r: None,  # type: ignore[arg-type,return-value]
        paragraph_refs=lambda _ids: {},
    )
    response = TestClient(create_app(services)).get("/search", params={"q": "bail"})
    engine.dispose()

    assert response.status_code == 504
    assert response.json()["code"] == "query_timeout"
