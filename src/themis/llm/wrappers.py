"""Behaviour every provider gets, as wrappers: retries, a response cache, usage records.

Each wrapper is itself an ``LLMProvider``, so they stack. ``themis.llm.factory`` builds
``Recording(Caching(Retrying(provider)))``: a cache hit is recorded as a cached call
with no cost, and a retried call is recorded once, with its total latency.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from themis import tracing
from themis.llm.base import (
    DEFAULT_PARAMS,
    Completion,
    LLMError,
    LLMProvider,
    Message,
    Params,
    Stream,
    TransientLLMError,
)


def _require(stream: Stream) -> Completion:
    if stream.completion is None:  # pragma: no cover - set once a stream is exhausted
        raise LLMError("stream finished without a completion")
    return stream.completion


# ---------- retries ----------


class Retrying:
    """Retry transient failures with exponential backoff and jitter.

    Only ``TransientLLMError`` is retried; a bad request fails at once. A stream is
    retried only if it fails before its first chunk, since text already shown to the
    user can't be taken back.
    """

    def __init__(
        self,
        inner: LLMProvider,
        attempts: int = 3,
        base_delay_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.inner = inner
        self.attempts = attempts
        self.base_delay_s = base_delay_s
        self._sleep = sleep

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def model(self) -> str:
        return self.inner.model

    def _delay(self, attempt: int) -> float:
        jitter = random.uniform(0.5, 1.0)  # noqa: S311 - spreading retries, not security
        return self.base_delay_s * (2.0 ** (attempt - 1)) * jitter

    def complete(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Completion:
        for attempt in range(1, self.attempts + 1):
            try:
                return self.inner.complete(messages, params)
            except TransientLLMError:
                if attempt == self.attempts:
                    raise
                self._sleep(self._delay(attempt))
        raise AssertionError("unreachable")

    def stream(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Stream:
        for attempt in range(1, self.attempts + 1):
            stream = self.inner.stream(messages, params)
            chunks = iter(stream)
            try:
                first = next(chunks, None)
            except TransientLLMError:
                if attempt == self.attempts:
                    raise
                self._sleep(self._delay(attempt))
                continue
            return _prepend(stream, chunks, first)
        raise AssertionError("unreachable")


def _prepend(stream: Stream, rest: Iterator[str], first: str | None) -> Stream:
    def chunks() -> Iterator[str]:
        if first is not None:
            yield first
        yield from rest

    def finish(_text: str) -> Completion:
        return _require(stream)

    return Stream(chunks(), finish)


# ---------- response cache ----------

CacheMode = Literal["off", "read-write", "replay"]


class CacheMissError(LLMError):
    """Replay mode found no recorded response (CI never calls a real model)."""


class Caching:
    """Store each response on disk, keyed on provider, model, messages and parameters.

    ``read-write`` answers from the cache when it can and records new responses.
    ``replay`` only answers from the cache and fails on a miss, so tests and CI replay
    recorded responses without network access or cost.
    """

    def __init__(self, inner: LLMProvider, directory: Path, mode: CacheMode) -> None:
        self.inner = inner
        self.directory = directory
        self.mode = mode

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def model(self) -> str:
        return self.inner.model

    def key(self, messages: Sequence[Message], params: Params) -> str:
        payload = {
            "provider": self.inner.name,
            "model": self.inner.model,
            "messages": [asdict(m) for m in messages],
            "params": params.key(),
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
        return hashlib.sha256(blob).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def _load(self, key: str) -> Completion | None:
        path = self._path(key)
        if self.mode == "off" or not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return replace(Completion(**data), cached=True, cost_usd=0.0, latency_ms=0.0)

    def _save(self, key: str, completion: Completion) -> None:
        if self.mode != "read-write":
            return
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(completion), ensure_ascii=False), encoding="utf-8")

    def _miss(self, key: str) -> None:
        if self.mode == "replay":
            raise CacheMissError(
                f"no recorded response {key[:12]} for {self.inner.name}/{self.model}"
            )

    def complete(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Completion:
        key = self.key(messages, params)
        cached = self._load(key)
        if cached:
            return cached
        self._miss(key)
        completion = self.inner.complete(messages, params)
        self._save(key, completion)
        return completion

    def stream(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Stream:
        key = self.key(messages, params)
        cached = self._load(key)
        if cached:
            hit = cached
            return Stream(iter([hit.text]), lambda _text: hit)
        self._miss(key)
        inner = self.inner.stream(messages, params)

        def finish(_text: str) -> Completion:
            completion = _require(inner)
            self._save(key, completion)
            return completion

        return Stream(iter(inner), finish)


# ---------- usage records ----------


@dataclass(frozen=True, slots=True)
class CallRecord:
    at: datetime
    purpose: str  # what the call was for: "route", "grade", "draft", ...
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    cached: bool
    error: str | None = None


class Recorder(Protocol):
    def record(self, call: CallRecord) -> None: ...


class MemoryRecorder:
    """Keeps records in a list: for tests, and for totals within one request."""

    def __init__(self) -> None:
        self.calls: list[CallRecord] = []

    def record(self, call: CallRecord) -> None:
        self.calls.append(call)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def tokens(self) -> tuple[int, int]:
        return sum(c.input_tokens for c in self.calls), sum(c.output_tokens for c in self.calls)


class Fanout:
    """Passes every record to several recorders, e.g. per-request totals and the database."""

    def __init__(self, *recorders: Recorder) -> None:
        self.recorders = recorders

    def record(self, call: CallRecord) -> None:
        for recorder in self.recorders:
            recorder.record(call)


class Recording:
    """Record every call (including failures) with its purpose, tokens, cost and latency."""

    def __init__(self, inner: LLMProvider, recorder: Recorder, purpose: str = "") -> None:
        self.inner = inner
        self.recorder = recorder
        self.purpose = purpose

    @property
    def name(self) -> str:
        return self.inner.name

    @property
    def model(self) -> str:
        return self.inner.model

    def for_purpose(self, purpose: str) -> Recording:
        """The same provider, labelling its calls with ``purpose``."""
        return Recording(self.inner, self.recorder, purpose)

    def _record(self, completion: Completion | None, started: float, error: str | None) -> None:
        latency = (time.perf_counter() - started) * 1000
        self.recorder.record(
            CallRecord(
                at=datetime.now(UTC),
                purpose=self.purpose,
                provider=self.name,
                model=self.model,
                input_tokens=completion.input_tokens if completion else 0,
                output_tokens=completion.output_tokens if completion else 0,
                cost_usd=completion.cost_usd if completion else 0.0,
                latency_ms=completion.latency_ms if completion and completion.cached else latency,
                cached=completion.cached if completion else False,
                error=error,
            )
        )

    def complete(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Completion:
        started = time.perf_counter()
        attributes: tracing.Attributes = {
            "gen_ai.system": self.name,
            "gen_ai.request.model": self.model,
            "gen_ai.request.max_tokens": params.max_tokens,
            "themis.llm.purpose": self.purpose,
        }
        with tracing.span(f"llm {self.purpose or 'call'}", attributes) as span:
            try:
                completion = self.inner.complete(messages, params)
            except LLMError as exc:
                self._record(None, started, f"{type(exc).__name__}: {exc}")
                tracing.fail(span, exc)
                raise
            tracing.annotate(
                span,
                {
                    "gen_ai.usage.input_tokens": completion.input_tokens,
                    "gen_ai.usage.output_tokens": completion.output_tokens,
                    "themis.llm.cost_usd": completion.cost_usd,
                    "themis.llm.cached": completion.cached,
                },
            )
        self._record(completion, started, None)
        return completion

    def stream(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Stream:
        started = time.perf_counter()
        inner = self.inner.stream(messages, params)

        def chunks() -> Iterator[str]:
            try:
                yield from inner
            except LLMError as exc:
                self._record(None, started, f"{type(exc).__name__}: {exc}")
                raise

        def finish(_text: str) -> Completion:
            completion = _require(inner)
            self._record(completion, started, None)
            return completion

        return Stream(chunks(), finish)
