"""A scripted provider: for tests, and for running the agent with no model at all.

Replies come from a function of the messages (default: echo the last user message), or
from a list of scripted replies and errors consumed in order. Token counts are word
counts, so cost and usage code is exercised without a model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from themis.llm.base import DEFAULT_PARAMS, Completion, Message, Params, Prices, Stream


def _echo(messages: Sequence[Message], _params: Params) -> str:
    users = [m.content for m in messages if m.role == "user"]
    return users[-1] if users else ""


class FakeProvider:
    def __init__(
        self,
        replies: Sequence[str | Exception] | Callable[[Sequence[Message], Params], str] = _echo,
        name: str = "fake",
        model: str = "fake-model",
        prices: Prices | None = None,
        chunk_words: int = 3,
    ) -> None:
        self.name = name
        self.model = model
        self.prices = prices or Prices()
        self.chunk_words = chunk_words
        self.calls: list[tuple[list[Message], Params]] = []
        self._script = None if callable(replies) else list(replies)
        self._reply = replies if callable(replies) else None

    def _next(self, messages: Sequence[Message], params: Params) -> str:
        self.calls.append((list(messages), params))
        if self._reply is not None:
            return self._reply(messages, params)
        if not self._script:
            raise AssertionError("FakeProvider ran out of scripted replies")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def _completion(self, messages: Sequence[Message], text: str) -> Completion:
        tokens_in = sum(len(m.content.split()) for m in messages)
        tokens_out = len(text.split())
        return Completion(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=tokens_in,
            output_tokens=tokens_out,
            cost_usd=self.prices.cost(self.model, tokens_in, tokens_out),
            latency_ms=0.0,
        )

    def complete(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Completion:
        return self._completion(messages, self._next(messages, params))

    def stream(self, messages: Sequence[Message], params: Params = DEFAULT_PARAMS) -> Stream:
        text = self._next(messages, params)
        words = text.split(" ")
        parts = [
            " ".join(words[i : i + self.chunk_words])
            + (" " if i + self.chunk_words < len(words) else "")
            for i in range(0, len(words), self.chunk_words)
        ]
        return Stream(iter(parts), lambda joined: self._completion(messages, joined))
