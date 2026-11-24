"""The HTTP API (#20): answers streamed as server-sent events, search, judgments, health.

    themis serve                     # http://127.0.0.1:8000/docs for the OpenAPI page

``POST /ask`` streams progress while the agent works, but never the draft itself: the
draft is unverified until the citation verifier has run (ADR-0004, ADR-0014), so the
answer is sent only once it is final. Events, in order:

- ``status`` once per finished step (classify, rewrite, retrieve, grade, draft,
  verify, decline), with a short message for the user and the step's numbers
- ``answer`` the verified text (only when Themis answers)
- ``citations`` the paragraphs it cites, each with a link to open it
- ``final`` everything at once: status, text, citations, reason, queries, every
  verification check and the model usage. A client may read only this event.
- ``error`` instead of the rest if something fails mid-way

Everything the app needs comes in through ``Services``, so tests swap in fakes.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any

import httpx
from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import Engine, text

from themis import __version__
from themis.agent.graph import Agent
from themis.agent.state import AgentResult, AgentState
from themis.api import catalog, schemas
from themis.config import SearchStrategy, Settings, get_settings
from themis.llm.factory import ProviderNotConfiguredError
from themis.llm.wrappers import MemoryRecorder, Recorder
from themis.references.filters import StatuteFilter
from themis.retrieval.base import Retriever, SearchFilters

log = logging.getLogger("themis.api")

ASK_EVENTS = """Server-sent events, in order:

- `status` (one per agent step): `{"step", "message", ...numbers}`
- `answer` (only when answered): `{"text", "display"}`, already verified; `text` cites
  sources as [S1], `display` is laid out for the audience (ADR-0005)
- `citations`: `[{"label", "paragraph": ParagraphRef}]`
- `final`: `{"status", "text", "display", "citations", "reason", "queries", "checks",
  "usage"}`
- `error` (instead of the rest, on failure): `{"detail"}`

The draft is never streamed: it isn't shown until the citation verifier has checked it."""


@dataclass
class Services:
    engine: Engine
    retriever: Callable[[str], Retriever]  # strategy name -> retriever
    agent: Callable[[Recorder], Agent]  # a fresh agent recording into this recorder
    # paragraph ids -> where each sits, for the citations of an answer
    paragraph_refs: Callable[[Sequence[int]], dict[int, schemas.ParagraphRef]]
    readiness: dict[str, Callable[[], None]] = field(default_factory=dict)  # raise if not ready
    default_strategy: SearchStrategy = "hybrid-rerank"


def create_app(services: Services) -> FastAPI:
    app = FastAPI(
        title="Themis",
        version=__version__,
        description="Legal research over Indian Supreme Court judgments. Every citation "
        "in an answer is checked against the paragraph it cites before it is shown.",
    )

    @app.exception_handler(ProviderNotConfiguredError)
    def _not_configured(_request: Request, exc: ProviderNotConfiguredError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.get("/healthz", response_model=schemas.Health, tags=["health"])
    def healthz() -> schemas.Health:
        """Liveness: the process is up."""
        return schemas.Health(status="ok")

    @app.get(
        "/readyz",
        response_model=schemas.Health,
        tags=["health"],
        responses={503: {"model": schemas.Health, "description": "A dependency is down"}},
    )
    def readyz() -> JSONResponse:
        """Readiness: the database and the language model can be reached."""
        checks = {}
        for name, check in services.readiness.items():
            try:
                check()
                checks[name] = "ok"
            except Exception as exc:  # report any failure, don't raise it
                checks[name] = f"{type(exc).__name__}: {exc}"[:300]
        ok = all(v == "ok" for v in checks.values())
        body = schemas.Health(status="ok" if ok else "unavailable", checks=checks)
        return JSONResponse(body.model_dump(), status_code=200 if ok else 503)

    @app.post(
        "/ask",
        tags=["answers"],
        response_class=StreamingResponse,
        responses={
            200: {"content": {"text/event-stream": {}}, "description": ASK_EVENTS},
            503: {"model": schemas.Problem, "description": "No language model configured"},
        },
    )
    def ask(request: schemas.AskRequest) -> StreamingResponse:
        """Answer a legal question from the judgments, with verified citations."""
        usage = MemoryRecorder()
        agent = services.agent(usage)  # fails here (503) if no model is configured
        return StreamingResponse(
            _ask_events(agent, request, usage, services.paragraph_refs),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get(
        "/search",
        response_model=schemas.SearchResults,
        tags=["search"],
        responses={422: {"description": "Invalid parameters"}},
    )
    def search(
        q: Annotated[
            str,
            Query(
                min_length=1,
                max_length=500,
                description='Words, and "quoted phrases" that must appear as written',
            ),
        ],
        strategy: SearchStrategy | None = None,
        limit: Annotated[int, Query(ge=1, le=50)] = 10,
        year_from: Annotated[int | None, Query(ge=1950, le=2100)] = None,
        year_to: Annotated[int | None, Query(ge=1950, le=2100)] = None,
        judge: Annotated[
            list[str] | None, Query(description="A judge on the bench; repeat for any of several")
        ] = None,
        statute: Annotated[str | None, Query(description='e.g. "crpc" or "arms-act-1959"')] = None,
        section: Annotated[str | None, Query(description='e.g. "438" or "13(1)(d)"')] = None,
    ) -> schemas.SearchResults:
        """Search paragraphs. The default strategy is the one /ask uses."""
        if section and not statute:
            raise HTTPException(422, "section needs statute")
        if year_from and year_to and year_from > year_to:
            raise HTTPException(422, "year_from is after year_to")
        name = strategy or services.default_strategy
        filters = SearchFilters(
            year_from=year_from,
            year_to=year_to,
            judges=tuple(judge or ()),
            statute=StatuteFilter(statute, section) if statute else None,
        )
        retriever = services.retriever(name)
        with services.engine.connect() as conn:
            started = time.perf_counter()
            hits = retriever.search(conn, q, filters, limit)
            took = (time.perf_counter() - started) * 1000
            results = catalog.search_hits(conn, hits)
        return schemas.SearchResults(query=q, strategy=name, hits=results, took_ms=round(took, 1))

    @app.get(
        "/judgments/{judgment_id}",
        response_model=schemas.Judgment,
        tags=["judgments"],
        responses={404: {"model": schemas.Problem}},
    )
    def judgment(judgment_id: int) -> schemas.Judgment:
        """A judgment's metadata, and how many paragraphs each opinion has."""
        with services.engine.connect() as conn:
            found = catalog.judgment(conn, judgment_id)
        if found is None:
            raise HTTPException(404, f"no judgment {judgment_id}")
        return found

    @app.get(
        "/judgments/{judgment_id}/paragraphs/{n}",
        response_model=schemas.Paragraph,
        tags=["judgments"],
        responses={404: {"model": schemas.Problem}},
    )
    def paragraph_by_number(
        judgment_id: int,
        n: Annotated[str, Path(description="The paragraph number as printed: 12, 2.1, 4a")],
        opinion: Annotated[
            int,
            Query(ge=1, description="Separate opinions number from 1 again; 1 is the lead opinion"),
        ] = 1,
    ) -> schemas.Paragraph:
        """A numbered paragraph, as a citation names it ("para 12")."""
        with services.engine.connect() as conn:
            found = catalog.paragraph_by_label(conn, judgment_id, n, opinion)
        if found is None:
            raise HTTPException(404, f"judgment {judgment_id} has no para {n} in opinion {opinion}")
        return found

    @app.get(
        "/paragraphs/{paragraph_id}",
        response_model=schemas.Paragraph,
        tags=["judgments"],
        responses={404: {"model": schemas.Problem}},
    )
    def paragraph(paragraph_id: int) -> schemas.Paragraph:
        """Any paragraph by id, including unnumbered parts: how answers link citations."""
        with services.engine.connect() as conn:
            found = catalog.paragraph_by_id(conn, paragraph_id)
        if found is None:
            raise HTTPException(404, f"no paragraph {paragraph_id}")
        return found

    return app


# ---------- /ask stream ----------


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def progress(step: str, update: AgentState) -> dict[str, Any]:
    """What a finished step tells the user, in words and numbers."""
    match step:
        case "classify":
            if update.get("in_scope", True):
                return {"message": "The question is about Indian law the judgments can answer"}
            return {"message": "The question is outside what Themis answers", "in_scope": False}
        case "rewrite":
            queries = update.get("queries", [])
            return {"message": f"Searching for: {'; '.join(queries)}", "queries": queries}
        case "retrieve":
            found = len(update.get("candidates", []))
            return {"message": f"Found {found} candidate paragraphs", "candidates": found}
        case "grade":
            relevant = len(update.get("relevant", []))
            return {"message": f"{relevant} paragraphs are relevant", "relevant": relevant}
        case "draft":
            return {"message": "Drafted an answer; checking every citation"}
        case "verify":
            checks = update.get("checks", [])
            cited = [c for c in checks if c.label is not None]
            supported = sum(1 for c in cited if c.supported)
            return {
                "message": f"{supported} of {len(cited)} citations are supported",
                "citations_checked": len(cited),
                "citations_supported": supported,
            }
        case "decline":
            return {"message": "Themis won't answer this; see why below"}
    return {"message": step}


def _ask_events(
    agent: Agent,
    request: schemas.AskRequest,
    usage: MemoryRecorder,
    paragraph_refs: Callable[[Sequence[int]], dict[int, schemas.ParagraphRef]],
) -> Iterator[str]:
    started = time.perf_counter()
    result: AgentResult | None = None
    try:
        for step, update in agent.steps(request.question, request.audience):
            yield sse("status", {"step": step, **progress(step, update)})
            result = update.get("result", result)
        if result is None:
            raise RuntimeError("the agent finished without a result")
        refs = paragraph_refs([c.paragraph_id for c in result.citations])
        citations = [
            schemas.Citation(label=c.label, paragraph=refs[c.paragraph_id]).model_dump()
            for c in result.citations
            if c.paragraph_id in refs
        ]
        if result.status == "answered":
            yield sse("answer", {"text": result.text, "display": result.display})
        yield sse("citations", citations)
        tokens_in, tokens_out = usage.tokens
        yield sse(
            "final",
            {
                "status": result.status,
                "text": result.text,
                "display": result.display,
                "citations": citations,
                "reason": result.reason,
                "queries": result.queries,
                "checks": [asdict(c) for c in result.checks],
                "usage": {
                    "model_calls": len(usage.calls),
                    "input_tokens": tokens_in,
                    "output_tokens": tokens_out,
                    "cost_usd": round(usage.cost_usd, 6),
                    "ms": round((time.perf_counter() - started) * 1000),
                },
            },
        )
    except Exception as exc:  # the stream has started: report it as an event
        log.exception("ask failed", extra={"question_chars": len(request.question)})
        yield sse("error", {"detail": f"{type(exc).__name__}: the answer could not be finished"})


# ---------- wiring for `themis serve` ----------


def _once[T](build: Callable[[], T]) -> Callable[[], T]:
    """Build on first use (models are big), once, even with concurrent requests."""
    lock = threading.Lock()
    built: list[T] = []

    def get() -> T:
        with lock:
            if not built:
                built.append(build())
            return built[0]

    return get


def build_services(settings: Settings) -> Services:
    # Imported here: they load model code that tests of the app don't need.
    from themis.agent.search import DatabaseSearch
    from themis.db import make_engine
    from themis.llm.factory import build_llm, core_provider
    from themis.llm.usage import DatabaseRecorder
    from themis.llm.wrappers import Fanout
    from themis.retrieval.strategies import build_retriever
    from themis.verify.verifier import build_verifier

    engine = make_engine(settings)
    retrievers: dict[str, Callable[[], Retriever]] = {}
    retrievers_lock = threading.Lock()

    def retriever(name: str) -> Retriever:
        with retrievers_lock:
            if name not in retrievers:
                retrievers[name] = _once(lambda: build_retriever(name, settings))
            get = retrievers[name]
        return get()

    verifier = _once(lambda: build_verifier(settings))

    def agent(recorder: Recorder) -> Agent:
        llm = build_llm(settings, Fanout(recorder, DatabaseRecorder(engine)))
        search = DatabaseSearch(engine, retriever(settings.search_strategy))
        return Agent(llm, search, verifier())

    def paragraph_refs(ids: Sequence[int]) -> dict[int, schemas.ParagraphRef]:
        with engine.connect() as conn:
            return catalog.paragraph_refs(conn, ids)

    def database() -> None:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))

    def language_model() -> None:
        core_provider(settings)  # raises if the provider can't be built
        if settings.llm_provider == "local":
            reply = httpx.get(f"{settings.ollama_url}/api/tags", timeout=2.0)
            reply.raise_for_status()
            models = {m["name"] for m in reply.json().get("models", [])}
            wanted = settings.llm_model
            if wanted not in models and f"{wanted}:latest" not in models:
                raise LookupError(f"Ollama is up but {wanted} isn't pulled")

    return Services(
        engine=engine,
        retriever=retriever,
        agent=agent,
        paragraph_refs=paragraph_refs,
        readiness={"database": database, "language_model": language_model},
        default_strategy=settings.search_strategy,
    )


def create_default() -> FastAPI:
    """The app with real services, for ``uvicorn --factory`` (see ``themis serve``)."""
    return create_app(build_services(get_settings()))
