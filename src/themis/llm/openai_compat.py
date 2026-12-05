"""The hosted provider: any server that speaks the OpenAI-compatible chat API (#17).

``POST {base_url}/chat/completions`` is offered by most hosted model vendors and by
local servers (vLLM, llama.cpp's server, LM Studio, and Ollama itself at ``/v1``), so
one client covers them all and no vendor is chosen in the code. The user brings the
base URL, an API key and the model's prices; nothing is sent anywhere unless
``THEMIS_LLM_PROVIDER=hosted`` is set.

Cost comes from the token counts the server returns (``usage``) and the configured
per-million prices. Structured output asks for ``response_format: json_schema``; a
server that ignores it still works, because ``structured()`` validates every reply and
asks again on a bad one.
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
    Prices,
    Stream,
    TransientLLMError,
)


class OpenAICompatibleProvider:
    name = "openai-compatible"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "",
        prices: Prices | None = None,
        timeout_s: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.prices = prices or Prices()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_s, headers=headers, transport=transport
        )

    def _body(self, messages: Sequence[Message], params: Params, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [asdict(m) for m in messages],
            "temperature": params.temperature,
            "max_tokens": params.max_tokens,
            "stream": stream,
        }
        if stream:
            body["stream_options"] = {"include_usage": True}
        if params.schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": params.schema},
            }
        return body

    def _completion(self, text: str, usage: dict[str, Any], started: float) -> Completion:
        tokens_in = int(usage.get("prompt_tokens") or 0)
        tokens_out = int(usage.get("completion_tokens") or 0)
        return Completion(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=self.prices.cost(self.model, tokens_in, tokens_out),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def complete(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Completion:
        started = time.perf_counter()
        with _translate_errors():
            response = self._client.post(
                "/chat/completions", json=self._body(messages, params, False)
            )
            _check(response)
            data: dict[str, Any] = response.json()
        text = data["choices"][0]["message"].get("content") or ""
        return self._completion(text, data.get("usage") or {}, started)

    def stream(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Stream:
        """Server-sent events: ``data: {chunk}`` lines, then ``data: [DONE]``. With
        ``include_usage`` the last chunk carries the token counts."""
        started = time.perf_counter()
        usage: dict[str, Any] = {}

        def chunks() -> Iterator[str]:
            body = self._body(messages, params, stream=True)
            with (
                _translate_errors(),
                self._client.stream("POST", "/chat/completions", json=body) as response,
            ):
                _check(response, read=True)
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line.removeprefix("data:").strip()
                    if payload == "[DONE]":
                        break
                    event = json.loads(payload)
                    if "error" in event:
                        raise LLMError(f"{self.name}: {event['error']}")
                    usage.update(event.get("usage") or {})
                    for choice in event.get("choices") or []:
                        if text := (choice.get("delta") or {}).get("content"):
                            yield text

        return Stream(chunks(), lambda text: self._completion(text, usage, started))


class _translate_errors:  # noqa: N801 - used as a context manager
    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: object, exc: BaseException | None, tb: object) -> None:
        if isinstance(exc, httpx.TimeoutException):
            raise TransientLLMError(f"hosted model timed out: {exc}") from exc
        if isinstance(exc, httpx.TransportError):
            raise TransientLLMError(f"hosted model unreachable: {exc}") from exc


def _check(response: httpx.Response, read: bool = False) -> None:
    if response.status_code < 400:
        return
    if read:
        response.read()
    message = f"hosted model HTTP {response.status_code}: {response.text[:200]}"
    if response.status_code >= 500 or response.status_code in (408, 429):
        raise TransientLLMError(message)
    raise LLMError(message)
