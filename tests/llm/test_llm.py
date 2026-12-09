import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from themis.config import Settings
from themis.llm.base import (
    DEFAULT_PARAMS,
    LLMError,
    Message,
    Params,
    Prices,
    StructuredOutputError,
    TransientLLMError,
    structured,
)
from themis.llm.factory import ProviderNotConfiguredError, build_llm, core_provider
from themis.llm.fake import FakeProvider
from themis.llm.ollama import OllamaProvider
from themis.llm.openai_compat import OpenAICompatibleProvider
from themis.llm.wrappers import CacheMissError, Caching, MemoryRecorder, Recording, Retrying

ASK = [Message("system", "You answer briefly."), Message("user", "What is bail?")]


# ---------- fake provider ----------


def test_fake_counts_tokens_and_prices_them() -> None:
    prices = Prices({"m": (1.0, 2.0)})
    provider = FakeProvider(["Bail is release pending trial."], model="m", prices=prices)

    completion = provider.complete(ASK)

    assert completion.text == "Bail is release pending trial."
    assert (completion.input_tokens, completion.output_tokens) == (6, 5)
    assert completion.cost_usd == pytest.approx((6 * 1.0 + 5 * 2.0) / 1_000_000)


def test_stream_yields_chunks_then_the_completion() -> None:
    stream = FakeProvider(["one two three four five"], chunk_words=2).stream(ASK)

    chunks = list(stream)

    assert chunks == ["one two ", "three four ", "five"]
    assert stream.completion is not None
    assert stream.completion.text == "one two three four five"


# ---------- structured output ----------


class Route(BaseModel):
    kind: str
    needs_search: bool


def test_structured_output_is_validated_and_the_schema_is_sent() -> None:
    provider = FakeProvider(['{"kind": "legal", "needs_search": true}'])

    route, completion = structured(provider, ASK, Route)

    assert route == Route(kind="legal", needs_search=True)
    assert provider.calls[0][1].schema == Route.model_json_schema()
    assert completion.output_tokens > 0


def test_an_invalid_reply_is_retried_with_the_error() -> None:
    provider = FakeProvider(["not json", '{"kind": "chat", "needs_search": false}'])

    route, _ = structured(provider, ASK, Route)

    assert route.kind == "chat"
    retry_messages = provider.calls[1][0]
    assert retry_messages[-2] == Message("assistant", "not json")
    assert "not valid" in retry_messages[-1].content


def test_structured_output_gives_up_after_the_attempts() -> None:
    provider = FakeProvider(['{"kind": 1}', '{"kind": 2}'])

    with pytest.raises(StructuredOutputError, match="Route"):
        structured(provider, ASK, Route)


# ---------- retries ----------


def test_transient_errors_are_retried_with_growing_delays() -> None:
    delays: list[float] = []
    inner = FakeProvider([TransientLLMError("503"), TransientLLMError("503"), "ok"])

    completion = Retrying(inner, attempts=3, base_delay_s=1.0, sleep=delays.append).complete(ASK)

    assert completion.text == "ok"
    assert len(delays) == 2
    assert 0.5 <= delays[0] <= 1.0
    assert 1.0 <= delays[1] <= 2.0


def test_permanent_errors_and_exhausted_retries_raise() -> None:
    bad = Retrying(FakeProvider([LLMError("400"), "never"]), sleep=lambda _s: None)
    with pytest.raises(LLMError, match="400"):
        bad.complete(ASK)

    flaky = Retrying(FakeProvider([TransientLLMError("x")] * 3), attempts=3, sleep=lambda _s: None)
    with pytest.raises(TransientLLMError):
        flaky.complete(ASK)


def test_a_stream_is_retried_only_before_its_first_chunk() -> None:
    class FailsBeforeFirstChunk(FakeProvider):
        failures = 1

        def stream(self, messages, params=DEFAULT_PARAMS):  # type: ignore[no-untyped-def]
            stream = super().stream(messages, params)
            if self.failures:
                self.failures -= 1

                def broken() -> Iterator[str]:
                    raise TransientLLMError("reset")
                    yield ""

                stream._chunks = broken()
            return stream

    inner = FailsBeforeFirstChunk(["first try lost", "second try works"])
    stream = Retrying(inner, sleep=lambda _s: None).stream(ASK)

    assert "".join(stream) == "second try works"
    assert stream.read().text == "second try works"


# ---------- response cache ----------


def test_read_write_cache_answers_repeats_without_calling_the_model(tmp_path: Path) -> None:
    inner = FakeProvider(
        ["cached answer", "should not be used"], prices=Prices({"fake-model": (1, 1)})
    )
    cache = Caching(inner, tmp_path, "read-write")

    first = cache.complete(ASK)
    second = cache.complete(ASK)

    assert len(inner.calls) == 1
    assert (first.cached, second.cached) == (False, True)
    assert second.text == "cached answer"
    assert second.cost_usd == 0.0
    assert cache.key(ASK, Params()) != cache.key(ASK, Params(temperature=0.7))


def test_replay_mode_never_calls_the_model(tmp_path: Path) -> None:
    Caching(FakeProvider(["recorded"]), tmp_path, "read-write").complete(ASK)
    inner = FakeProvider([])
    replay = Caching(inner, tmp_path, "replay")

    assert replay.complete(ASK).text == "recorded"
    with pytest.raises(CacheMissError):
        replay.complete([Message("user", "a question never recorded")])
    assert inner.calls == []


def test_streams_are_cached_once_finished(tmp_path: Path) -> None:
    inner = FakeProvider(["streamed reply here"])
    cache = Caching(inner, tmp_path, "read-write")
    "".join(cache.stream(ASK))

    again = cache.stream(ASK)

    assert "".join(again) == "streamed reply here"
    assert again.read().cached
    assert len(inner.calls) == 1


# ---------- usage records ----------


def test_every_call_is_recorded_with_its_purpose_and_cost() -> None:
    recorder = MemoryRecorder()
    prices = Prices({"fake-model": (1.0, 1.0)})
    llm = Recording(FakeProvider(["a b", "c d e"], prices=prices), recorder)

    llm.for_purpose("route").complete(ASK)
    "".join(llm.for_purpose("draft").stream(ASK))

    assert [c.purpose for c in recorder.calls] == ["route", "draft"]
    assert recorder.tokens == (12, 5)
    assert recorder.cost_usd == pytest.approx(17 / 1_000_000)


def test_failed_calls_are_recorded_too() -> None:
    recorder = MemoryRecorder()
    llm = Recording(FakeProvider([LLMError("bad request")]), recorder, purpose="grade")

    with pytest.raises(LLMError):
        llm.complete(ASK)

    (call,) = recorder.calls
    assert call.error == "LLMError: bad request"
    assert call.output_tokens == 0


# ---------- Ollama ----------


def ollama(handler) -> OllamaProvider:  # type: ignore[no-untyped-def]
    client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    return OllamaProvider("qwen2.5:3b", client=client)


def test_ollama_request_and_token_counts() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"kind": "legal"}'},
                                         "prompt_eval_count": 31, "eval_count": 7})  # fmt: skip

    completion = ollama(handler).complete(ASK, Params(max_tokens=50, schema={"type": "object"}))

    assert seen["model"] == "qwen2.5:3b"
    assert seen["stream"] is False
    assert seen["think"] is False  # reasoning models answer directly (#32)
    assert seen["format"] == {"type": "object"}
    assert seen["options"] == {"temperature": 0.0, "num_predict": 50, "num_ctx": 8192}
    assert (completion.input_tokens, completion.output_tokens, completion.cost_usd) == (31, 7, 0.0)


def test_ollama_streams_ndjson() -> None:
    lines = [{"message": {"content": "Bail "}}, {"message": {"content": "is release."}},
             {"done": True, "prompt_eval_count": 10, "eval_count": 3}]  # fmt: skip
    body = "\n".join(json.dumps(line) for line in lines)

    stream = ollama(lambda _r: httpx.Response(200, text=body)).stream(ASK)

    assert list(stream) == ["Bail ", "is release."]
    assert stream.read().output_tokens == 3


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(503, text="overloaded"), TransientLLMError),
        (httpx.Response(429, text="slow down"), TransientLLMError),
        (httpx.Response(404, text="model not found"), LLMError),
    ],
)
def test_ollama_http_errors_are_classified(response: httpx.Response, error: type) -> None:
    with pytest.raises(error) as raised:
        ollama(lambda _r: response).complete(ASK)
    assert type(raised.value) is error


def test_ollama_not_running_is_transient() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TransientLLMError, match="is it running"):
        ollama(refuse).complete(ASK)


# ---------- factory ----------


def test_factory_builds_the_wrapped_provider(tmp_path: Path) -> None:
    settings = Settings(llm_provider="fake", llm_cache="read-write", llm_cache_dir=tmp_path)
    recorder = MemoryRecorder()

    llm = build_llm(settings, recorder)
    llm.complete(ASK)
    llm.complete(ASK)

    assert [c.cached for c in recorder.calls] == [False, True]
    assert any(tmp_path.rglob("*.json"))


def test_hosted_provider_needs_a_url() -> None:
    with pytest.raises(ProviderNotConfiguredError, match="THEMIS_HOSTED_URL"):
        build_llm(Settings(llm_provider="hosted"), MemoryRecorder())


def test_one_setting_switches_to_the_hosted_provider() -> None:
    settings = Settings(
        llm_provider="hosted",
        hosted_url="https://models.example/v1",
        hosted_api_key=SecretStr("k"),
        llm_model="m",
        hosted_price_in=2.0,
    )

    core = core_provider(settings)

    assert isinstance(core, OpenAICompatibleProvider)
    assert core.prices.cost("m", 1_000_000, 0) == 2.0


# ---------- OpenAI-compatible (hosted) ----------

JSON_OBJECT = Params(max_tokens=50, schema={"type": "object"})


def hosted(handler, prices: Prices | None = None, api_key: str = "") -> OpenAICompatibleProvider:  # type: ignore[no-untyped-def]
    transport = httpx.MockTransport(handler)
    return OpenAICompatibleProvider("m", "https://models.example/v1/", api_key, prices,
                                    transport=transport)  # fmt: skip


def test_hosted_request_tokens_and_cost() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": '{"kind": "legal"}'}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
        })  # fmt: skip

    completion = hosted(handler, Prices({"m": (3.0, 15.0)})).complete(ASK, JSON_OBJECT)

    assert seen["path"] == "/v1/chat/completions"
    assert seen["model"] == "m"
    assert (seen["max_tokens"], seen["temperature"], seen["stream"]) == (50, 0.0, False)
    schema = {"name": "reply", "schema": {"type": "object"}}
    assert seen["response_format"] == {"type": "json_schema", "json_schema": schema}
    assert completion.text == '{"kind": "legal"}'
    assert (completion.input_tokens, completion.output_tokens) == (1000, 500)
    assert completion.cost_usd == pytest.approx(0.0105)  # 1000 * 3 + 500 * 15, per million


def test_hosted_sends_the_api_key_and_survives_missing_usage() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization", "")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    completion = hosted(handler, api_key="secret-key").complete(ASK)

    assert seen["auth"] == "Bearer secret-key"
    assert (completion.input_tokens, completion.cost_usd) == (0, 0.0)


def test_hosted_streams_server_sent_events() -> None:
    events = [{"choices": [{"delta": {"role": "assistant"}}]},
              {"choices": [{"delta": {"content": "Bail "}}]},
              {"choices": [{"delta": {"content": "is release."}}]},
              {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3}}]  # fmt: skip
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, text=body)

    stream = hosted(handler).stream(ASK)

    assert list(stream) == ["Bail ", "is release."]
    assert stream.read().output_tokens == 3
    assert seen["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(503, text="overloaded"), TransientLLMError),
        (httpx.Response(429, text="rate limited"), TransientLLMError),
        (httpx.Response(401, text="bad key"), LLMError),
        (httpx.Response(400, text="bad request"), LLMError),
    ],
)
def test_hosted_http_errors_are_classified(response: httpx.Response, error: type) -> None:
    with pytest.raises(error) as raised:
        hosted(lambda _r: response).complete(ASK)
    assert type(raised.value) is error


def test_hosted_unreachable_is_transient() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(TransientLLMError, match="unreachable"):
        hosted(refuse).complete(ASK)
