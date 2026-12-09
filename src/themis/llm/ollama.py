"""The local provider: a model served by Ollama (https://ollama.com), over its HTTP API.

Runs on the user's machine, so nothing leaves it and every call costs nothing. Token
counts come from Ollama's own response (``prompt_eval_count``, ``eval_count``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from typing import Any

import httpx

from themis.llm.base import (
    DEFAULT_PARAMS,
    Completion,
    LLMError,
    Message,
    Params,
    Stream,
    TransientLLMError,
)


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout_s: float = 120.0,
        client: httpx.Client | None = None,
        think: bool = False,
        num_ctx: int = 8192,
    ) -> None:
        self.model = model
        # Reasoning models (qwen3, deepseek-r1, ...) think before answering unless told not
        # to: minutes more per call on a CPU. Models without the mode ignore "think": false.
        self.think = think
        # Ollama's default window is 4096 tokens: a re-ask carries the sources and the
        # whole draft, and a wordy draft overflowed it (HTTP 400). Set it explicitly.
        self.num_ctx = num_ctx
        self._client = client or httpx.Client(base_url=base_url, timeout=timeout_s)

    def _body(self, messages: Sequence[Message], params: Params, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [asdict(m) for m in messages],
            "stream": stream,
            "think": self.think,
            "options": {
                "temperature": params.temperature,
                "num_predict": params.max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if params.schema is not None:
            body["format"] = params.schema
        return body

    def _completion(self, text: str, data: dict[str, Any], started: float) -> Completion:
        return Completion(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            cost_usd=0.0,
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def complete(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Completion:
        started = time.perf_counter()
        data = self._post(self._body(messages, params, stream=False))
        return self._completion(data["message"]["content"], data, started)

    def stream(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Stream:
        started = time.perf_counter()
        final: dict[str, Any] = {}

        def chunks() -> Iterator[str]:
            body = self._body(messages, params, stream=True)
            with (
                _translate_errors(),
                self._client.stream("POST", "/api/chat", json=body) as response,
            ):
                _check(response, read=True)
                for line in response.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise LLMError(f"ollama: {event['error']}")
                    if event.get("done"):
                        final.update(event)
                    elif text := event.get("message", {}).get("content"):
                        yield text

        return Stream(chunks(), lambda text: self._completion(text, final, started))

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        with _translate_errors():
            response = self._client.post("/api/chat", json=body)
            _check(response)
            data: dict[str, Any] = response.json()
            return data


class _translate_errors:  # noqa: N801 - used as a context manager
    """Map httpx failures onto the LLM error types the wrappers understand."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: object, exc: BaseException | None, tb: object) -> None:
        if isinstance(exc, httpx.TimeoutException):
            raise TransientLLMError(f"ollama timed out: {exc}") from exc
        if isinstance(exc, httpx.TransportError):
            raise TransientLLMError(f"ollama unreachable (is it running?): {exc}") from exc


def _check(response: httpx.Response, read: bool = False) -> None:
    if response.status_code < 400:
        return
    if read:
        response.read()
    message = f"ollama HTTP {response.status_code}: {response.text[:200]}"
    if response.status_code >= 500 or response.status_code == 429:
        raise TransientLLMError(message)
    raise LLMError(message)
