"""One error format for the whole API, request ids, access logs and a body size cap (#21).

Every error, whatever raised it, is an RFC 9457 problem document::

    HTTP/1.1 429 Too Many Requests
    Content-Type: application/problem+json
    Retry-After: 8

    {"type": "about:blank", "title": "Too Many Requests", "status": 429,
     "code": "rate_limited", "detail": "...", "request_id": "3f9c..."}

``code`` is stable and meant for programs; ``detail`` is for people. Validation errors
add ``errors``: one ``{"field", "message"}`` per problem. Unexpected errors are logged
with the request id and returned as a bare 500, so internals never reach the client.
Every response carries ``X-Request-ID`` (the client's, if it sent a sane one).
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import nullcontext
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode
from sqlalchemy.exc import OperationalError
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from themis import tracing
from themis.llm.factory import ProviderNotConfiguredError

log = logging.getLogger("themis.api")

_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")
_CODES = {
    400: "bad_request", 401: "unauthorized", 403: "forbidden", 404: "not_found",
    405: "method_not_allowed", 413: "body_too_large", 422: "invalid_request",
    429: "rate_limited", 500: "internal_error", 503: "unavailable", 504: "timeout",
}  # fmt: skip


class ApiError(Exception):
    def __init__(
        self, status: int, code: str, detail: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.headers = headers or {}


class BodyTooLargeError(HTTPException):
    """An HTTPException so FastAPI passes it through while reading the body (it turns any
    other exception raised there into a 400)."""

    code = "body_too_large"

    def __init__(self, limit: int) -> None:
        super().__init__(413, f"request bodies are limited to {limit} bytes")


def request_id(request: Request) -> str:
    return str(request.scope.get("state", {}).get("request_id", ""))


def problem(
    status: int,
    code: str,
    detail: str,
    rid: str,
    headers: dict[str, str] | None = None,
    **extra: Any,
) -> JSONResponse:
    body = {
        "type": "about:blank",
        "title": HTTPStatus(status).phrase,
        "status": status,
        "code": code,
        "detail": detail,
        "request_id": rid,
        **extra,
    }
    return JSONResponse(body, status, headers=headers, media_type="application/problem+json")


def install(app: FastAPI, max_body_bytes: int) -> None:
    """Add the error handlers and the request guard to ``app``."""

    @app.exception_handler(ApiError)
    def _api_error(request: Request, exc: ApiError) -> JSONResponse:
        return problem(exc.status, exc.code, exc.detail, request_id(request), exc.headers)

    @app.exception_handler(StarletteHTTPException)
    def _http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _CODES.get(exc.status_code, "error")
        return problem(exc.status_code, code, str(exc.detail), request_id(request),
                       dict(exc.headers or {}))  # fmt: skip

    @app.exception_handler(RequestValidationError)
    def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"field": ".".join(str(p) for p in e["loc"] if p not in ("body", "query", "path")),
             "message": e["msg"]}
            for e in exc.errors()
        ]  # fmt: skip
        detail = "; ".join(f"{e['field'] or 'body'}: {e['message']}" for e in errors)
        return problem(422, "invalid_request", detail, request_id(request), errors=errors)

    @app.exception_handler(ProviderNotConfiguredError)
    def _no_model(request: Request, exc: ProviderNotConfiguredError) -> JSONResponse:
        return problem(503, "no_language_model", str(exc), request_id(request))

    @app.exception_handler(OperationalError)
    def _database(request: Request, exc: OperationalError) -> JSONResponse:
        rid = request_id(request)
        if type(exc.orig).__name__ == "QueryCanceled":  # statement_timeout
            return problem(504, "query_timeout", "the database query took too long", rid)
        log.warning("database unavailable", extra={"request_id": rid, "error": str(exc.orig)})
        return problem(503, "database_unavailable", "the database can't be reached", rid)

    @app.exception_handler(Exception)
    def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        rid = request_id(request)
        log.error("unhandled error", exc_info=exc, extra={"request_id": rid})
        return problem(500, "internal_error", "something went wrong; quote the request id", rid)

    app.add_middleware(RequestGuard, max_body_bytes=max_body_bytes)


class RequestGuard:
    """Gives every request an id, caps the body size and writes one access-log line."""

    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        supplied = headers.get("x-request-id", "")
        rid = supplied if _REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex[:16]
        state = scope.setdefault("state", {})
        state["request_id"] = rid
        started = time.perf_counter()
        status = 500

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = rid
            await send(message)

        method = scope["method"]
        # FastAPI opens the server span itself (method, route, status, URL); add ours to
        # it, and open one only if nothing is recording (e.g. another server in front).
        current = trace.get_current_span()
        server = (
            nullcontext(current)
            if current.is_recording()
            else tracing.tracer.start_as_current_span(
                f"{method} {scope['path']}", kind=SpanKind.SERVER,
                attributes={"http.request.method": method, "url.path": scope["path"]},
            )
        )  # fmt: skip
        with server as span:
            span.set_attribute("themis.request_id", rid)
            try:
                length = headers.get("content-length", "")
                if length.isdigit() and int(length) > self.max_body_bytes:
                    too_large = BodyTooLargeError(self.max_body_bytes)
                    response = problem(413, too_large.code, too_large.detail, rid)
                    await response(scope, receive, send_with_id)
                    return
                await self.app(scope, self._limited(receive), send_with_id)
            finally:
                route = getattr(scope.get("route"), "path", None)
                if route:  # the template, e.g. /paragraphs/{paragraph_id}: fewer span names
                    span.update_name(f"{method} {route}")
                tracing.annotate(span, {"http.route": route, "http.response.status_code": status,
                                        "themis.caller": state.get("caller")})  # fmt: skip
                if status >= 500:
                    span.set_status(Status(StatusCode.ERROR))
                log.info(
                    "request",
                    extra={
                        "request_id": rid,
                        "method": method,
                        "path": scope["path"],
                        "status": status,
                        "ms": round((time.perf_counter() - started) * 1000, 1),
                        "caller": state.get("caller", "-"),
                    },
                )

    def _limited(self, receive: Receive) -> Receive:
        """For bodies sent without a Content-Length: stop reading past the cap."""
        received = 0

        async def wrapped() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise BodyTooLargeError(self.max_body_bytes)
            return message

        return wrapped
