"""The one interface the rest of Themis uses to talk to a language model (ADR-0003).

Nothing outside ``themis.llm`` imports a vendor SDK. A provider turns a list of messages
into a ``Completion`` that carries the text and what it cost: tokens, US dollars and
milliseconds. Streaming yields text as it arrives and hands over the same ``Completion``
at the end. Structured output (query rewriting, grading) asks for JSON matching a
pydantic model and validates it.

Providers are composed from small wrappers (``themis.llm.factory``): a real provider at
the core, then retries, then the response cache, then usage recording.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ValidationError

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class Params:
    """Generation settings. ``schema`` asks for JSON matching that JSON Schema."""

    temperature: float = 0.0
    max_tokens: int = 1024
    schema: dict[str, object] | None = None

    def key(self) -> dict[str, object]:
        return {"temperature": self.temperature, "max_tokens": self.max_tokens,
                "schema": self.schema}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Completion:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    cached: bool = False


DEFAULT_PARAMS = Params()


class LLMError(Exception):
    """A call failed in a way that retrying won't fix (bad request, unknown model)."""


class TransientLLMError(LLMError):
    """A call failed in a way that may succeed on retry (timeout, overload, 5xx)."""


class StructuredOutputError(LLMError):
    """The model's reply wasn't valid JSON for the requested schema."""


class LLMProvider(Protocol):
    @property
    def name(self) -> str:
        """Provider name recorded with every call, e.g. "ollama"."""
        ...

    @property
    def model(self) -> str: ...

    def complete(
        self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS
    ) -> Completion: ...

    def stream(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Stream: ...


class Stream:
    """Text chunks as they arrive; ``completion`` is set once the stream is exhausted."""

    def __init__(self, chunks: Iterator[str], finish: Callable[[str], Completion]) -> None:
        self._chunks = chunks
        self._finish = finish
        self._parts: list[str] = []
        self.completion: Completion | None = None

    def __iter__(self) -> Iterator[str]:
        for chunk in self._chunks:
            self._parts.append(chunk)
            yield chunk
        self.completion = self._finish("".join(self._parts))

    def read(self) -> Completion:
        """Consume the rest of the stream and return the completion."""
        for _ in self:
            pass
        if self.completion is None:  # pragma: no cover - set by __iter__
            raise LLMError("stream finished without a completion")
        return self.completion


@dataclass(slots=True)
class Prices:
    """US dollars per million tokens, by model. Models not listed cost nothing (local)."""

    per_million: dict[str, tuple[float, float]] = field(default_factory=dict)

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        price_in, price_out = self.per_million.get(model, (0.0, 0.0))
        return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def structured[T: BaseModel](
    provider: LLMProvider,
    messages: Sequence[Message],
    model: type[T],
    params: Params = DEFAULT_PARAMS,
    attempts: int = 2,
) -> tuple[T, Completion]:
    """Ask for JSON matching ``model`` and validate it.

    An invalid reply is retried once with the validation error appended, which fixes
    most slips by small local models. Each attempt is a separate, recorded call.
    """
    schema = model.model_json_schema()
    request = list(messages)
    error = ""
    for _ in range(attempts):
        completion = provider.complete(
            request,
            Params(temperature=params.temperature, max_tokens=params.max_tokens, schema=schema),
        )
        try:
            return model.model_validate(json.loads(completion.text)), completion
        except (json.JSONDecodeError, ValidationError) as exc:
            error = str(exc).splitlines()[0]
            request = [
                *messages,
                Message("assistant", completion.text),
                Message("user", f"That reply was not valid: {error}. Reply with JSON only."),
            ]
    raise StructuredOutputError(f"no valid {model.__name__} after {attempts} attempts: {error}")
