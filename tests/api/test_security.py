"""API keys, rate limits, size caps, timeouts and the error format (#21)."""

import json
import time
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip(
    "langgraph.graph",
    reason="langgraph can't load here (e.g. a blocked DLL); run poe test-docker",
    exc_type=ImportError,
)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.agent.test_graph import ARREST, REASONS, FakeSearch
from tests.api.test_app import QUERY, client, events
from themis.agent.state import Passage
from themis.api.app import Services, _ask_events, _on_own_thread
from themis.api.schemas import AskRequest
from themis.api.security import Policy, RateLimiter, key_id
from themis.config import Settings
from themis.llm.wrappers import MemoryRecorder
from themis.retrieval.base import SearchFilters

KEY = "k" * 20
OTHER = "o" * 20


def guarded(**policy: Any) -> TestClient:
    return client(policy=Policy(**({"keys": frozenset({KEY, OTHER})} | policy)))


def lookup(c: TestClient, **headers: str):  # type: ignore[no-untyped-def]
    return c.get("/search", params={"q": "bail", "section": "438"}, headers=headers)


# ---------- keys ----------


def test_without_a_key_every_data_endpoint_is_401() -> None:
    c = guarded()

    for response in (
        c.post("/ask", json={"question": "Is bail a right?"}),
        c.get("/search", params={"q": "bail"}),
        c.get("/judgments/1"),
        c.get("/judgments/1/paragraphs/2"),
        c.get("/paragraphs/1"),
    ):
        assert response.status_code == 401
        assert response.json()["code"] == "unauthorized"
        assert response.headers["www-authenticate"] == "Bearer"


def test_a_wrong_key_is_401_and_a_right_one_in_either_header_gets_through() -> None:
    c = guarded()

    assert lookup(c, authorization="Bearer wrong-key-wrong-key").status_code == 401
    # 422 = past auth, stopped by validation (section without statute), no database needed
    assert lookup(c, authorization=f"Bearer {KEY}").status_code == 422
    assert lookup(c, **{"x-api-key": OTHER}).status_code == 422


def test_health_and_docs_need_no_key() -> None:
    c = guarded()

    for path in ("/healthz", "/readyz", "/docs", "/openapi.json"):
        assert c.get(path).status_code == 200, path


def test_the_openapi_page_documents_both_ways_to_send_a_key() -> None:
    schemes = guarded().get("/openapi.json").json()["components"]["securitySchemes"]

    assert {s["type"] for s in schemes.values()} == {"http", "apiKey"}


def test_keys_are_identified_by_hash_never_by_value() -> None:
    assert key_id(KEY).startswith("key:")
    assert KEY not in key_id(KEY)
    assert Policy().caller(None, "10.0.0.1") == "ip:10.0.0.1"  # open API: by address


def test_keys_must_be_long_and_prod_must_have_them() -> None:
    from themis.api.app import build_services

    with pytest.raises(ValueError, match="16 characters"):
        Settings(api_keys="short")
    assert Settings(api_keys=f" {KEY} , {OTHER} ").api_key_set == {KEY, OTHER}
    assert KEY not in repr(Settings(api_keys=KEY))
    with pytest.raises(RuntimeError, match="THEMIS_API_KEYS"):
        build_services(Settings(env="prod"))


# ---------- rate limits ----------


def test_rate_limit_is_per_key_with_retry_after() -> None:
    c = guarded(reads_per_minute=2)
    mine = {"authorization": f"Bearer {KEY}"}

    assert [lookup(c, **mine).status_code for _ in range(3)] == [422, 422, 429]
    limited = lookup(c, **mine)
    assert limited.json()["code"] == "rate_limited"
    assert 1 <= int(limited.headers["retry-after"]) <= 30
    assert lookup(c, **{"x-api-key": OTHER}).status_code == 422  # another key isn't affected


def test_asking_has_its_own_tighter_limit() -> None:
    c = guarded(ask_per_minute=1, reads_per_minute=100)
    mine = {"authorization": f"Bearer {KEY}"}

    first = c.post("/ask", json={"question": "Is bail a right?"}, headers=mine)
    second = c.post("/ask", json={"question": "Is bail a right?"}, headers=mine)

    assert first.status_code == 200
    assert second.status_code == 429
    assert lookup(c, **mine).status_code == 422  # reads still allowed


def test_buckets_refill_over_time() -> None:
    now = [0.0]
    limiter = RateLimiter(per_minute=60, clock=lambda: now[0])

    assert all(limiter.take("a") == 0 for _ in range(60))
    assert limiter.take("a") == pytest.approx(1.0)
    now[0] += 1.0
    assert limiter.take("a") == 0


def test_idle_callers_are_forgotten_so_memory_stays_bounded() -> None:
    now = [0.0]
    limiter = RateLimiter(per_minute=5, clock=lambda: now[0])
    limiter.MAX_CALLERS = 3
    for caller in "abc":
        limiter.take(caller)
    now[0] += 120
    limiter.take("d")

    assert set(limiter._buckets) == {"d"}


# ---------- size, errors, request ids ----------


def test_oversized_bodies_are_refused_before_parsing() -> None:
    c = client(policy=Policy(max_body_bytes=1024))

    response = c.post("/ask", content=json.dumps({"question": "x" * 2000}),
                      headers={"content-type": "application/json"})  # fmt: skip

    assert response.status_code == 413
    assert response.json()["code"] == "body_too_large"


def test_bodies_without_a_length_are_capped_while_reading() -> None:
    c = client(policy=Policy(max_body_bytes=1024))

    def chunks() -> Iterator[bytes]:
        yield b'{"question": "'
        yield b"x" * 2000
        yield b'"}'

    response = c.post("/ask", content=chunks(), headers={"content-type": "application/json"})

    assert response.status_code == 413


def test_validation_errors_list_each_field() -> None:
    response = client().post("/ask", json={"question": "hi", "audience": "judge"})

    body = response.json()
    assert body["status"] == 422
    assert body["code"] == "invalid_request"
    assert {e["field"] for e in body["errors"]} == {"question", "audience"}


def test_unknown_routes_use_the_same_format() -> None:
    response = client().get("/nowhere")

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_unexpected_errors_are_a_bare_500_with_the_request_id() -> None:
    def broken(_name: str) -> Any:
        raise RuntimeError("secret internals")

    app_client = client(retriever=broken)
    app_client = TestClient(app_client.app, raise_server_exceptions=False)

    response = app_client.get("/search", params={"q": "bail"}, headers={"x-request-id": "req-1"})

    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert response.json()["request_id"] == "req-1"
    assert "secret" not in response.text


def test_every_response_carries_a_request_id() -> None:
    c = client()

    given = c.get("/healthz", headers={"x-request-id": "abc-123"})
    made = c.get("/healthz")
    unsafe = c.get("/healthz", headers={"x-request-id": "<script>"})

    assert given.headers["x-request-id"] == "abc-123"
    assert len(made.headers["x-request-id"]) == 16
    assert unsafe.headers["x-request-id"] != "<script>"


def test_a_slow_answer_ends_with_a_timeout_event() -> None:
    class SlowSearch(FakeSearch):
        def __call__(self, query: str, filters: SearchFilters, limit: int) -> list[Passage]:
            time.sleep(0.05)
            return super().__call__(query, filters, limit)

    app = client(search=SlowSearch({QUERY: [ARREST, REASONS]})).app
    assert isinstance(app, FastAPI)
    services: Services = app.state.services
    stream = "".join(
        _ask_events(services.agent(MemoryRecorder()), AskRequest(question="Is bail a right?"),
                    MemoryRecorder(), services.paragraph_refs, "req-9", timeout_s=0.01)
    )  # fmt: skip

    name, data = events(stream)[-1]
    assert name == "error"
    assert data == {"code": "timeout", "detail": "no answer within 0 s", "request_id": "req-9"}


def test_a_long_step_sends_keep_alive_comments_and_still_answers() -> None:
    class SlowSearch(FakeSearch):
        def __call__(self, query: str, filters: SearchFilters, limit: int) -> list[Passage]:
            time.sleep(0.1)
            return super().__call__(query, filters, limit)

    app = client(search=SlowSearch({QUERY: [ARREST, REASONS]})).app
    assert isinstance(app, FastAPI)
    services: Services = app.state.services
    stream = "".join(
        _ask_events(services.agent(MemoryRecorder()), AskRequest(question="Is bail a right?"),
                    MemoryRecorder(), services.paragraph_refs, "req-7", heartbeat_s=0.02)
    )  # fmt: skip

    assert ": keep-alive\n\n" in stream
    assert events(stream)[-1][0] == "final"


def test_closing_the_stream_stops_the_work_at_the_next_step() -> None:
    finished: list[str] = []

    def steps() -> Iterator[tuple[str, int]]:
        for name in ("one", "two", "three"):
            time.sleep(0.05)
            finished.append(name)
            yield name, 0

    stream = _on_own_thread(steps(), heartbeat_s=1.0)
    assert next(stream) == ("one", 0)
    stream.close()  # the client went away
    time.sleep(0.2)

    assert finished[:2] == ["one", "two"]
    assert "three" not in finished
