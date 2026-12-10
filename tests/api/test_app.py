"""The API without a database: /ask streaming, health, validation and the OpenAPI page."""

import json
from collections.abc import Sequence
from typing import Any

import pytest

pytest.importorskip(
    "langgraph.graph",
    reason="langgraph can't load here (e.g. a blocked DLL); run poe test-docker",
    exc_type=ImportError,
)

from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from tests.agent.test_graph import ARREST, GOOD_DRAFT, REASONS, FakeSearch, scripted
from tests.fakes import OverlapNLI
from themis.agent.graph import Agent
from themis.agent.state import Passage
from themis.api import schemas
from themis.api.app import Services, create_app
from themis.llm.factory import ProviderNotConfiguredError
from themis.llm.fake import FakeProvider
from themis.llm.wrappers import Recorder, Recording
from themis.retrieval.base import SearchFilters
from themis.verify.verifier import Verifier

QUERY = "arrest without warrant cognisable offence"
FAKE = "The court awarded ten lakh rupees as compensation [S1]."


def refs(ids: Sequence[int]) -> dict[int, schemas.ParagraphRef]:
    return {
        i: schemas.ParagraphRef(
            paragraph_id=i,
            judgment_id=7,
            anchor=f"[A v. State, para {i}]",
            kind="numbered",
            label=str(i),
            opinion=1,
            opinion_label=None,
            url=f"/paragraphs/{i}",
        )
        for i in ids
    }


def client(draft: str = GOOD_DRAFT, search: Any = None, **services: Any) -> TestClient:
    search = search or FakeSearch({QUERY: [ARREST, REASONS]})

    def agent(recorder: Recorder) -> Agent:
        llm = Recording(FakeProvider(scripted(draft=draft)), recorder)
        return Agent(llm, search, Verifier(OverlapNLI()))

    defaults: dict[str, Any] = {
        "engine": create_engine("postgresql+psycopg://nobody@127.0.0.1:1/none"),  # never used
        "retriever": lambda _name: None,
        "agent": agent,
        "paragraph_refs": refs,
    }
    return TestClient(create_app(Services(**(defaults | services))))


def events(body: str) -> list[tuple[str, Any]]:
    parsed = []
    for block in body.strip().split("\n\n"):
        if block.startswith(":"):  # a keep-alive comment
            continue
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        parsed.append((lines["event"], json.loads(lines["data"])))
    return parsed


def ask(c: TestClient, question: str = "Can police arrest without a warrant?", **body: Any):  # type: ignore[no-untyped-def]
    return c.post("/ask", json={"question": question, **body})


def test_ask_streams_each_step_then_the_verified_answer() -> None:
    response = ask(client())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    stream = events(response.text)
    names = [name for name, _ in stream]
    steps = [data["step"] for name, data in stream if name == "status"]
    assert steps == ["classify", "rewrite", "retrieve", "grade", "draft", "verify"]
    assert names[-3:] == ["answer", "citations", "final"]
    answer, citations, final = (data for _, data in stream[-3:])
    assert answer["text"] == GOOD_DRAFT
    assert answer["display"].endswith(
        "Sources:\n[1] A v. State, 2022 INSC 1, para 20\n[2] A v. State, 2022 INSC 1, para 21"
    )
    assert [(c["label"], c["paragraph"]["url"]) for c in citations] == [
        ("S1", "/paragraphs/1"),
        ("S2", "/paragraphs/2"),
    ]
    assert final["status"] == "answered"
    assert final["citations"] == citations
    assert [c["method"] for c in final["checks"]] == ["nli", "nli"]
    assert final["usage"]["model_calls"] == 4


def test_the_unverified_draft_is_never_streamed() -> None:
    response = ask(client(draft=f"{GOOD_DRAFT} {FAKE}"))

    stream = events(response.text)
    shown = [data for name, data in stream if name in ("status", "answer", "citations")]
    assert "lakh" not in json.dumps(shown)
    verify = next(data for name, data in stream if name == "status" and data["step"] == "verify")
    assert verify["citations_checked"] == 3
    assert verify["citations_supported"] == 2
    final = stream[-1][1]
    assert final["text"] == GOOD_DRAFT
    assert final["reason"] == "removed 1 unsupported sentence(s); removed 1 unsupported citation(s)"


def test_a_declined_question_has_no_answer_event() -> None:
    stream = events(ask(client(draft=FAKE)).text)

    assert "answer" not in [name for name, _ in stream]
    final = stream[-1][1]
    assert final["status"] == "declined"
    assert final["citations"] == []
    assert final["checks"][0]["supported"] is False


def test_the_audience_reaches_the_draft_prompt() -> None:
    provider = FakeProvider(scripted())
    search = FakeSearch({QUERY: [ARREST, REASONS]})

    def agent(recorder: Recorder) -> Agent:
        return Agent(Recording(provider, recorder), search, Verifier(OverlapNLI()))

    ask(client(agent=agent), audience="practitioner")

    draft_system = next(m[0].content for m, _ in provider.calls if "[S1]" in m[0].content)
    assert "practising advocate" in draft_system


def test_a_failure_mid_stream_becomes_an_error_event() -> None:
    def broken(_query: str, _filters: SearchFilters, _limit: int) -> list[Passage]:
        raise ConnectionError("database went away")

    stream = events(ask(client(search=broken)).text)

    assert stream[-1][0] == "error"
    assert stream[-1][1]["code"] == "internal_error"
    assert stream[-1][1]["request_id"]
    assert "database went away" not in stream[-1][1]["detail"]  # internals stay in the log


def test_no_configured_model_is_a_503_before_streaming() -> None:
    def agent(_recorder: Recorder) -> Agent:
        raise ProviderNotConfiguredError("no hosted vendor is implemented yet")

    response = ask(client(agent=agent))

    assert response.status_code == 503
    assert response.json()["code"] == "no_language_model"
    assert response.json()["detail"] == "no hosted vendor is implemented yet"


@pytest.mark.parametrize(
    "body",
    [{"question": "hi"}, {"question": "Is bail a right?", "audience": "judge"}, {}],
)
def test_bad_ask_requests_are_rejected(body: dict[str, str]) -> None:
    assert client().post("/ask", json=body).status_code == 422


def test_search_needs_a_statute_for_a_section() -> None:
    response = client().get("/search", params={"q": "bail", "section": "438"})

    assert response.status_code == 422
    assert response.json()["detail"] == "section needs statute"
    assert response.headers["content-type"] == "application/problem+json"


def test_healthz_is_always_ok() -> None:
    assert client().get("/healthz").json() == {"status": "ok", "checks": {}}


def test_readyz_reports_every_dependency_and_fails_if_one_is_down() -> None:
    def down() -> None:
        raise ConnectionError("connection refused")

    ready = client(readiness={"database": lambda: None})
    not_ready = client(readiness={"database": lambda: None, "language_model": down})

    assert ready.get("/readyz").status_code == 200
    response = not_ready.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {
        "status": "unavailable",
        "checks": {"database": "ok", "language_model": "ConnectionError: connection refused"},
    }


def test_the_openapi_page_documents_every_endpoint() -> None:
    spec = client().get("/openapi.json").json()

    assert set(spec["paths"]) == {
        "/healthz",
        "/readyz",
        "/ask",
        "/search",
        "/judgments/{judgment_id}",
        "/judgments/{judgment_id}/paragraphs/{n}",
        "/paragraphs/{paragraph_id}",
    }
    assert "text/event-stream" in spec["paths"]["/ask"]["post"]["responses"]["200"]["content"]
    assert "never streamed" in spec["paths"]["/ask"]["post"]["responses"]["200"]["description"]
    assert client().get("/docs").status_code == 200


def test_the_demo_page_is_served_with_a_strict_content_security_policy() -> None:
    from themis.api.security import Policy

    c = client(policy=Policy(keys=frozenset({"k" * 20})))  # the page itself needs no key

    page = c.get("/")
    script = c.get("/static/app.js")
    styles = c.get("/static/app.css")

    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "unsafe-inline" not in csp
    assert '<script src="/static/app.js" defer></script>' in page.text
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert styles.status_code == 200
    assert "/" not in c.get("/openapi.json").json()["paths"]


def test_the_page_never_inserts_server_text_as_html() -> None:
    from pathlib import Path

    script = Path("src/themis/api/static/app.js").read_text(encoding="utf-8")

    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in script
