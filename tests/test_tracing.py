"""Tracing (#26): one trace per request, through every step, without question text."""

from collections.abc import Mapping
from typing import Any

import pytest

pytest.importorskip(
    "langgraph.graph",
    reason="langgraph can't load here (e.g. a blocked DLL); run poe test-docker",
    exc_type=ImportError,
)

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.agent.test_graph import ARREST, GOOD_DRAFT, REASONS, FakeSearch, agent, scripted
from tests.api.test_app import QUERY, client
from themis import tracing
from themis.retrieval.base import NO_FILTERS, Hit, traced_search

QUESTION = "Can the police arrest my brother Ravi without a warrant?"
_EXPORTER = InMemorySpanExporter()
_configured: list[bool] = []


@pytest.fixture
def spans() -> InMemorySpanExporter:
    if not _configured:  # the global provider can be set once per process
        provider = tracing.configure("themis-test", _EXPORTER, batch=False)
        assert provider is not None
        _configured.append(True)
    _EXPORTER.clear()
    return _EXPORTER


def attrs(span: ReadableSpan) -> Mapping[str, Any]:
    return span.attributes or {}


def by_name(finished: tuple[ReadableSpan, ...]) -> dict[str, ReadableSpan]:
    return {s.name: s for s in finished}


def parent_of(span: ReadableSpan, finished: tuple[ReadableSpan, ...]) -> ReadableSpan | None:
    ids = {s.context.span_id: s for s in finished}
    return ids.get(span.parent.span_id) if span.parent else None


def test_without_an_endpoint_tracing_stays_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)

    assert tracing.configure("themis-test") is None


def test_an_agent_run_is_one_span_with_a_child_per_step(spans: InMemorySpanExporter) -> None:
    themis, _ = agent(scripted(), FakeSearch({QUERY: [ARREST, REASONS]}))

    themis.ask(QUESTION)

    finished = spans.get_finished_spans()
    named = by_name(finished)
    run = named["agent.ask"]
    for step in ("classify", "rewrite", "retrieve", "grade", "draft", "verify"):
        assert parent_of(named[f"agent.{step}"], finished) is run
    assert attrs(run)["themis.status"] == "answered"
    assert attrs(run)["themis.citations"] == 2
    assert attrs(named["agent.verify"])["themis.citations_supported"] == 2
    assert attrs(named["agent.grade"])["themis.relevant"] == 2
    assert len({s.context.trace_id for s in finished}) == 1


def test_model_calls_and_citation_checks_sit_under_their_step(
    spans: InMemorySpanExporter,
) -> None:
    themis, _ = agent(scripted(), FakeSearch({QUERY: [ARREST, REASONS]}))

    themis.ask(QUESTION)

    finished = spans.get_finished_spans()
    llm = [s for s in finished if s.name.startswith("llm ")]
    assert {s.name for s in llm} == {"llm classify", "llm rewrite", "llm grade", "llm draft"}
    draft = next(s for s in llm if s.name == "llm draft")
    assert parent_of(draft, finished).name == "agent.draft"  # type: ignore[union-attr]
    assert attrs(draft)["gen_ai.request.model"] == "fake-model"
    assert "gen_ai.usage.output_tokens" in attrs(draft)
    checks = [s for s in finished if s.name == "verify.citation"]
    assert [attrs(c)["themis.method"] for c in checks] == ["nli", "nli"]
    assert all(parent_of(c, finished).name == "agent.verify" for c in checks)  # type: ignore[union-attr]


def test_an_api_request_is_the_root_of_its_trace(spans: InMemorySpanExporter) -> None:
    response = client().post("/ask", json={"question": QUESTION})
    assert response.status_code == 200

    finished = spans.get_finished_spans()
    named = by_name(finished)
    server = named["POST /ask"]
    assert server.parent is None
    assert attrs(server)["http.response.status_code"] == 200
    assert attrs(server)["themis.request_id"] == response.headers["x-request-id"]
    # the agent ran on worker threads, yet joined the request's trace
    assert parent_of(named["agent.ask"], finished) is server
    assert len({s.context.trace_id for s in finished}) == 1


def test_span_names_use_route_templates(spans: InMemorySpanExporter) -> None:
    client().get("/search", params={"q": "bail", "section": "438"})

    server = by_name(spans.get_finished_spans())["GET /search"]
    assert attrs(server)["http.route"] == "/search"
    assert attrs(server)["http.response.status_code"] == 422


def test_retrieval_spans_record_strategy_filters_and_hits(spans: InMemorySpanExporter) -> None:
    class Two:
        name = "fulltext"

        def search(self, *_args: Any) -> list[Hit]:
            return [Hit(1, 1, 1.0), Hit(2, 1, 0.5)]

    traced_search(Two(), None, "bail", NO_FILTERS, 5)  # type: ignore[arg-type]

    (span,) = spans.get_finished_spans()
    assert span.name == "retrieve fulltext"
    assert attrs(span)["themis.hits"] == 2
    assert attrs(span)["themis.limit"] == 5


def test_no_question_or_answer_text_is_ever_recorded(spans: InMemorySpanExporter) -> None:
    client().post("/ask", json={"question": QUESTION})

    recorded = " ".join(
        str(value) for s in spans.get_finished_spans() for value in (s.attributes or {}).values()
    )
    for private in ("Ravi", "brother", "warrant", GOOD_DRAFT[:20]):
        assert private not in recorded


def test_each_sql_statement_is_a_span_without_its_parameters(
    spans: InMemorySpanExporter,
) -> None:
    from sqlalchemy import create_engine, text

    engine = create_engine("sqlite://")
    tracing.instrument_database(engine)
    with engine.connect() as conn:
        conn.execute(text("SELECT :secret AS x"), {"secret": "Ravi's case"})
        with pytest.raises(Exception, match="no such table"):
            conn.execute(text("SELECT * FROM missing"))

    ok, failed = spans.get_finished_spans()
    assert ok.name == "db SELECT"
    assert attrs(ok)["db.query.text"] == "SELECT ? AS x"
    assert "Ravi" not in str(attrs(ok))
    assert failed.status.status_code.name == "ERROR"
