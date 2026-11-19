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
