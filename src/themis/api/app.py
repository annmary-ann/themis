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

import contextvars
import json
import logging
import math
import queue
import threading
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path as FilePath
from typing import Annotated, Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Engine, text

from themis import __version__
from themis.agent.graph import Agent
from themis.agent.state import AgentResult, AgentState
from themis.api import catalog, errors, schemas
from themis.api.errors import ApiError
from themis.api.security import Policy, RateLimiter
from themis.config import SearchStrategy, Settings, get_settings
from themis.llm.wrappers import MemoryRecorder, Recorder
from themis.references.filters import StatuteFilter
from themis.retrieval.base import Retriever, SearchFilters, traced_search

log = logging.getLogger("themis.api")

ASK_EVENTS = """Server-sent events, in order:

- `status` (one per agent step): `{"step", "message", ...numbers}`
- `answer` (only when answered): `{"text", "display"}`, already verified; `text` cites
  sources as [S1], `display` is laid out for the audience (ADR-0005)
- `citations`: `[{"label", "paragraph": ParagraphRef}]`
- `final`: `{"status", "text", "display", "citations", "reason", "queries", "checks",
  "usage"}`
- `error` (instead of the rest, on failure or timeout): `{"code", "detail", "request_id"}`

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
    policy: Policy = field(default_factory=Policy)  # keys, rate limits, size and time caps


_bearer = HTTPBearer(auto_error=False, description="Authorization: Bearer <API key>")
_api_key = APIKeyHeader(name="X-API-Key", auto_error=False, description="Or send the key here")
STATIC = FilePath(__file__).parent / "static"
# The page loads only its own script and styles and talks only to this API.
PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
    "form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}
PROBLEMS: dict[int | str, dict[str, Any]] = {
    401: {"model": schemas.Problem, "description": "Missing or unknown API key"},
    413: {"model": schemas.Problem, "description": "Request body too large"},
    422: {"model": schemas.Problem, "description": "Invalid request"},
    429: {"model": schemas.Problem, "description": "Rate limit; see Retry-After"},
}


def create_app(services: Services) -> FastAPI:
    policy = services.policy
    app = FastAPI(
        title="Themis",
        version=__version__,
        description="Legal research over Indian Supreme Court judgments. Every citation "
        "in an answer is checked against the paragraph it cites before it is shown.\n\n"
        "Send an API key as `Authorization: Bearer <key>` or `X-API-Key`. Errors are "
        "`application/problem+json` with a stable `code` and the `request_id` to quote.",
    )
    app.state.services = services
    errors.install(app, policy.max_body_bytes)

    def guard(limiter: RateLimiter) -> Callable[..., str]:
        def caller(
            request: Request,
            bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
            api_key: Annotated[str | None, Depends(_api_key)],
        ) -> str:
            presented = bearer.credentials if bearer else api_key
            client = request.client.host if request.client else "unknown"
            who = policy.caller(presented, client)
            if who is None:
                raise ApiError(401, "unauthorized", "a valid API key is required",
                               {"WWW-Authenticate": "Bearer"})  # fmt: skip
            request.state.caller = who
            wait = limiter.take(who)
            if wait:
                raise ApiError(
                    429, "rate_limited", f"limit is {limiter.per_minute} per minute; retry later",
                    {"Retry-After": str(math.ceil(wait))},
                )  # fmt: skip
            return who

        return caller

    asking = [Depends(guard(RateLimiter(policy.ask_per_minute)))]
    reading = [Depends(guard(RateLimiter(policy.reads_per_minute)))]

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        """The demo page (#22): ask, watch the steps, open every citation."""
        return FileResponse(STATIC / "index.html", headers=PAGE_HEADERS)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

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
        dependencies=asking,
        response_class=StreamingResponse,
        responses={
            200: {"content": {"text/event-stream": {}}, "description": ASK_EVENTS},
            503: {"model": schemas.Problem, "description": "No language model configured"},
            **PROBLEMS,
        },
    )
    def ask(body: schemas.AskRequest, request: Request) -> StreamingResponse:
        """Answer a legal question from the judgments, with verified citations."""
        usage = MemoryRecorder()
        agent = services.agent(usage)  # fails here (503) if no model is configured
        return StreamingResponse(
            _ask_events(
                agent,
                body,
                usage,
                services.paragraph_refs,
                request_id=errors.request_id(request),
                timeout_s=policy.ask_timeout_s,
                heartbeat_s=policy.heartbeat_s or None,
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get(
        "/search",
        response_model=schemas.SearchResults,
        tags=["search"],
        dependencies=reading,
        responses=PROBLEMS,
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
            hits = traced_search(retriever, conn, q, filters, limit)
            took = (time.perf_counter() - started) * 1000
            results = catalog.search_hits(conn, hits)
        return schemas.SearchResults(query=q, strategy=name, hits=results, took_ms=round(took, 1))

    @app.get(
        "/judgments/{judgment_id}",
        response_model=schemas.Judgment,
        tags=["judgments"],
        dependencies=reading,
        responses={404: {"model": schemas.Problem}, **PROBLEMS},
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
        dependencies=reading,
        responses={404: {"model": schemas.Problem}, **PROBLEMS},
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
        dependencies=reading,
        responses={404: {"model": schemas.Problem}, **PROBLEMS},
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
            cited = [c for c in checks if c.cites]
            supported = sum(1 for c in cited if c.supported)
            return {
                "message": f"{supported} of {len(cited)} citations are supported",
                "citations_checked": len(cited),
                "citations_supported": supported,
            }
        case "decline":
            return {"message": "Themis won't answer this; see why below"}
    return {"message": step}


class AskTimeoutError(Exception):
    pass


_DONE = object()


def _on_own_thread[T](items: Iterator[T], heartbeat_s: float) -> Generator[T | None]:
    """Iterate ``items`` on a thread of its own, yielding None every ``heartbeat_s`` while
    the next item is still coming. Closing this generator (the client went away, or the
    deadline passed) stops the work at the next item instead of leaving it running."""
    channel: queue.Queue[tuple[str, Any]] = queue.Queue()
    stop = threading.Event()

    def pump() -> None:
        try:
            for item in items:
                if stop.is_set():
                    break
                channel.put(("item", item))
            channel.put(("done", _DONE))
        except BaseException as exc:  # handed to the consumer, which re-raises it
            channel.put(("error", exc))
        finally:
            close = getattr(items, "close", None)
            if close is not None:
                close()

    context = contextvars.copy_context()  # keeps the request's trace and log context
    threading.Thread(target=context.run, args=(pump,), name="ask", daemon=True).start()
    try:
        while True:
            try:
                kind, value = channel.get(timeout=heartbeat_s)
            except queue.Empty:
                yield None
                continue
            if kind == "item":
                yield value
            elif kind == "done":
                return
            else:
                raise value
    finally:
        stop.set()


def _ask_events(
    agent: Agent,
    body: schemas.AskRequest,
    usage: MemoryRecorder,
    paragraph_refs: Callable[[Sequence[int]], dict[int, schemas.ParagraphRef]],
    request_id: str = "",
    timeout_s: float | None = None,
    heartbeat_s: float | None = None,
) -> Iterator[str]:
    """The /ask event stream. The deadline is checked as each step finishes and at every
    heartbeat. With ``heartbeat_s``, a ": keep-alive" comment is sent whenever a step has
    run that long without news, so proxies don't close a connection that's only waiting
    for the model (a step can take minutes on a CPU)."""
    started = time.perf_counter()
    result: AgentResult | None = None
    steps = agent.steps(body.question, body.audience)
    try:
        for item in _on_own_thread(steps, heartbeat_s) if heartbeat_s else steps:
            if timeout_s is not None and time.perf_counter() - started > timeout_s:
                raise AskTimeoutError(f"no answer within {timeout_s:.0f} s")
            if item is None:
                yield ": keep-alive\n\n"
                continue
            step, update = item
            yield sse("status", {"step": step, **progress(step, update)})
            result = update.get("result", result)
            if timeout_s is not None and time.perf_counter() - started > timeout_s:
                raise AskTimeoutError(f"no answer within {timeout_s:.0f} s")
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
    except AskTimeoutError as exc:
        log.warning("ask timed out", extra={"request_id": request_id})
        yield sse("error", {"code": "timeout", "detail": str(exc), "request_id": request_id})
    except Exception:  # the stream has started: report it as an event, details to the log
        log.exception("ask failed", extra={"request_id": request_id})
        yield sse(
            "error",
            {
                "code": "internal_error",
                "detail": "the answer could not be finished; quote the request id",
                "request_id": request_id,
            },
        )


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

    if settings.env == "prod" and not settings.api_key_set:
        raise RuntimeError("THEMIS_API_KEYS must be set when THEMIS_ENV=prod")
    if not settings.api_key_set:
        log.warning("THEMIS_API_KEYS is empty: the API is open to anyone who can reach it")
    engine = make_engine(settings, statement_timeout_ms=settings.api_statement_timeout_ms)
    from themis import tracing

    tracing.instrument_database(engine)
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
        return Agent(
            llm,
            search,
            verifier(),
            neighbours=search.neighbours,
            judgment_texts=search.judgment_texts,
        )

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
        policy=Policy(
            keys=settings.api_key_set,
            ask_per_minute=settings.api_ask_per_minute,
            reads_per_minute=settings.api_reads_per_minute,
            max_body_bytes=settings.api_max_body_bytes,
            ask_timeout_s=settings.api_ask_timeout_s,
            heartbeat_s=settings.api_heartbeat_s,
        ),
    )


def create_default() -> FastAPI:
    """The app with real services, for ``uvicorn --factory`` (see ``themis serve``)."""
    from themis import tracing

    tracing.configure("themis-api")  # exports only if OTEL_EXPORTER_OTLP_ENDPOINT is set
    return create_app(build_services(get_settings()))
