"""OpenTelemetry tracing (#26): one trace per request, through every step.

    OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 themis serve   # Jaeger: :16686

Spans: the API request, the agent run and each graph step, every retrieval call, every
language-model call (purpose, model, tokens, cost) and the verification of every
citation (method, entailment). Database statements come from the SQLAlchemy
instrumentation.

Nothing is exported unless ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set, so tests, the CLI and
CI run with the no-op tracer. Question and answer text are never recorded, only their
lengths, because questions can be personal.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from sqlalchemy import Engine, event

from themis import __version__

log = logging.getLogger("themis.tracing")
tracer = trace.get_tracer("themis", __version__)

Attributes = Mapping[str, str | int | float | bool | None]
MAX_STATEMENT_CHARS = 2000


def configure(
    service: str, exporter: SpanExporter | None = None, batch: bool = True
) -> TracerProvider | None:
    """Install a tracer provider that exports to ``exporter``, or to the OTLP endpoint in
    the environment. Returns None (tracing stays off) if there is neither. ``batch=False``
    exports each span as it ends (tests)."""
    if exporter is None:
        if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            return None
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        exporter = OTLPSpanExporter()
    provider = TracerProvider(
        resource=Resource.create({"service.name": service, "service.version": __version__})
    )
    provider.add_span_processor(
        BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
    )
    trace.set_tracer_provider(provider)
    log.info("tracing on", extra={"service": service})
    return provider


def instrument_database(engine: Engine) -> None:
    """A span per SQL statement: the statement, never its parameters (#26).

    Our own listener, because opentelemetry-instrumentation-sqlalchemy refuses
    SQLAlchemy 2.1. SQLAlchemy's cursor events are stable public API."""

    @event.listens_for(engine, "before_cursor_execute")
    def _start(_conn: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        context = _args[-2]  # (parameters, context, executemany)
        operation = statement.lstrip().split(None, 1)[0].upper() if statement.strip() else "SQL"
        context._themis_span = tracer.start_span(
            f"db {operation}",
            kind=SpanKind.CLIENT,
            attributes={"db.system.name": "postgresql", "db.operation.name": operation,
                        "db.query.text": statement[:MAX_STATEMENT_CHARS]},
        )  # fmt: skip

    @event.listens_for(engine, "after_cursor_execute")
    def _end(_conn: Any, cursor: Any, *_args: Any) -> None:
        span = getattr(_args[-2], "_themis_span", None)
        if span is not None:
            if cursor.rowcount is not None and cursor.rowcount >= 0:
                span.set_attribute("db.response.returned_rows", cursor.rowcount)
            span.end()

    @event.listens_for(engine, "handle_error")
    def _error(exception_context: Any) -> None:
        span = getattr(exception_context.execution_context, "_themis_span", None)
        if span is not None:
            fail(span, exception_context.original_exception)
            span.end()


def _clean(attributes: Attributes) -> dict[str, str | int | float | bool]:
    return {k: v for k, v in attributes.items() if v is not None}


@contextmanager
def span(
    name: str, attributes: Attributes | None = None, context: Context | None = None
) -> Iterator[Span]:
    """A child of the current span (or of ``context``), recording any exception."""
    clean = _clean(attributes or {})
    with tracer.start_as_current_span(name, context=context, attributes=clean) as s:
        yield s


def annotate(target: Span, attributes: Attributes) -> None:
    target.set_attributes(_clean(attributes))


def fail(target: Span, error: BaseException) -> None:
    target.record_exception(error)
    target.set_status(Status(StatusCode.ERROR, type(error).__name__))
