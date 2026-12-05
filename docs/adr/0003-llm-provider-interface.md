# ADR-0003: One LLM provider interface, with hosted and local models behind a switch

- **Status:** Accepted
- **Date:** 2026-11-19

## Context

Themis uses a language model to rewrite queries, draft answers and, for hard cases, judge whether a paragraph supports a claim. There are two reasonable places to run that model:

- **A hosted API model** gives the best answer quality and needs no local hardware, but every question and every retrieved paragraph is sent to a third party, and each call costs money.
- **A local open model** (served by Ollama) keeps all text on the machine and costs nothing per call, but answers are usually weaker and slower on ordinary hardware.

Which trade-off is right depends on who runs Themis. A student on a laptop with no budget, a law firm that can't send client-adjacent queries outside, and a public demo all want different things. How large the quality gap really is, per audience, is also an open question worth measuring.

## Decision

Define one **`LLMProvider` interface** with two implementations, **hosted** and **local**, selected by `THEMIS_LLM_PROVIDER=hosted|local`. The rest of the system never imports a vendor SDK directly.

The interface covers:

- text generation, streaming, and structured output (for query rewriting and judging)
- per-call records of input and output tokens, cost (zero for local) and latency
- retries with backoff and a timeout
- a **response cache** keyed on provider, model, prompt and parameters, so tests and CI replay recorded responses without API calls or cost

**Embeddings, reranking and NLI verification always run locally**, whatever the provider setting. Indexing the corpus never depends on an external API.

## Alternatives considered

- **Hosted only.** Simpler, but makes privacy impossible and ties every run to a paid account.
- **Local only.** Strong privacy story, but answer quality would hold the whole project back, and there'd be nothing to compare against.
- **Use a framework's model abstraction directly everywhere.** LangChain already wraps many providers, and the implementations will use it. But cost tracking, caching and the eval hooks belong to Themis, so they sit in Themis's own thin interface on top.

## Consequences

- Switching providers is one setting, which makes a **hosted vs local comparison** on the same eval set straightforward (#32). That comparison is groundwork for later research on privacy and cost trade-offs in retrieval-augmented generation.
- Prompts must work acceptably on both a strong hosted model and a smaller local one. Prompt changes are checked on both in the eval harness.
- The cache makes CI deterministic and free, but cached responses can go stale when prompts change. The cache key includes a hash of the prompt template, so any prompt change forces fresh responses.

## Implementation notes (#17, 2026-11-23)

- **Package:** `themis.llm`.
  - `LLMProvider` has `complete` and `stream`. `structured()` asks for JSON matching a pydantic model and retries once with the validation error.
  - Every call returns a `Completion` with tokens, US-dollar cost and latency.
- **Wrappers** stack as `Recording(Caching(Retrying(core)))`:
  - **Retries** cover timeouts, 429 and 5xx with exponential backoff and jitter. A stream is retried only before its first chunk.
  - **The cache** has three modes: `off`, `read-write`, and `replay`. Replay fails on a miss, so CI never calls a model.
  - **Usage recording** writes every call, failures and cache hits included, with its purpose (`route`, `grade`, `draft`, …) to the `llm_calls` table (migration 0009).
- **No framework dependency for the providers.** The local provider is a thin `httpx` client for Ollama's `/api/chat`, with JSON-schema `format` for structured output. This proved simpler than wrapping a framework's model classes. LangGraph (#18) calls these providers directly.
- **The cache key is the full request**: provider, model, the exact messages and the parameters. So any change to a rendered prompt is a new key; no separate template hash is needed.
- **The hosted vendor isn't chosen yet.** `THEMIS_LLM_PROVIDER=hosted` raises a clear error until one is added: one class with the same two methods, plus its prices in `Prices`.

## Update (#17, 2026-12-05): one OpenAI-compatible client instead of a vendor

- **No vendor is chosen in the code.** `hosted` is `OpenAICompatibleProvider` (`themis.llm.openai_compat`), a thin `httpx` client for `POST {THEMIS_HOSTED_URL}/chat/completions`. Most hosted vendors serve that API, and so do local servers, so the user brings a URL, a key and the model's prices. Nothing costs anything unless they do.
- **Cost** is computed from the server's `usage` token counts and `THEMIS_HOSTED_PRICE_IN`/`_OUT` (US dollars per million tokens). A server that returns no `usage` records 0 tokens rather than failing.
- **Structured output** asks for `response_format: json_schema`. A server that ignores it still works, because `structured()` validates every reply and asks once more on a bad one.
- **Streaming** reads server-sent events and asks for usage in the last chunk (`stream_options.include_usage`).
- **Checked end to end** by pointing it at Ollama's own OpenAI-compatible endpoint (`http://host.docker.internal:11434/v1`): the agent answered the NDPS question (h07) with 3 verified citations in 4 calls, and each call was logged with provider `openai-compatible`, its tokens and its cost (at test prices of $0.10/$0.40 per million). The only setting changed from the local run was the provider and its URL.
- **Not done:** a comparison with a strong hosted model (#32) needs a real vendor key and is left to whoever has one.
- **Default local model:** `qwen2.5:3b`. It is small enough to run next to the Docker stack on a 15 GB laptop, and it is the weak end of the #32 comparison. `fake` is a third provider setting that scripts replies, for tests and for running the agent with no model.
